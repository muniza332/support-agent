"""Run with: python -m pytest. Uses a scripted stand-in for the LLM, so no API key is needed."""
import sqlite3
import threading
import time

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

import app as web
from support.graph import build_graph
from support.store import SqliteStore


class FakeLLM:
    """Returns the scripted replies in order."""

    def __init__(self, *replies):
        self.replies = list(replies)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.replies.pop(0)


def say(text):
    return AIMessage(text)


def call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call-{name}-{args.get('order_id')}"}])


CFG = {"configurable": {"thread_id": "test-thread-1"}}


def make(tmp_path, *replies):
    """A new graph over the same files, which is what a restart looks like."""
    store = SqliteStore(tmp_path / "s.sqlite")
    saver = SqliteSaver(sqlite3.connect(tmp_path / "c.sqlite", check_same_thread=False))
    return build_graph(FakeLLM(*replies), store, saver), store


def ask(graph, text, customer="C001"):
    return graph.invoke({"messages": [HumanMessage(text)], "customer_id": customer}, CFG)


def tool_results(result):
    return [m.content for m in result["messages"] if isinstance(m, ToolMessage)]


@pytest.mark.parametrize("agent", ["order_agent", "refund_agent", "policy_agent"])
def test_supervisor_routes(tmp_path, agent):
    graph, _ = make(tmp_path, say(agent), say("hello"))
    assert ask(graph, "hi")["next_agent"] == agent


def test_policy_search(tmp_path):
    graph, _ = make(tmp_path, say("policy_agent"), call("search_policies", query="shipping fee"), say("done"))
    assert "Rs. 250" in tool_results(ask(graph, "shipping cost?"))[0]


def test_cancel_waits_then_resumes_after_restart(tmp_path):
    graph, store = make(tmp_path, say("order_agent"), call("cancel_order", order_id="1001"))
    result = ask(graph, "cancel 1001")
    assert result["__interrupt__"] and result["approval_status"] == "pending"
    assert store.get_order("1001")["status"] == "processing"

    graph, store = make(tmp_path, say("Cancelled."))
    result = graph.invoke(Command(resume={"approved": True}), CFG)
    assert result["approval_status"] == "approved" and result["order_id"] == "1001"
    assert store.get_order("1001")["status"] == "cancelled"


def test_rejected_refund_changes_nothing(tmp_path):
    graph, store = make(tmp_path, say("refund_agent"),
                        call("process_refund", order_id="1002", reason="too small"), say("Sorry."))
    ask(graph, "refund 1002")
    result = graph.invoke(Command(resume={"approved": False, "note": "need photos"}), CFG)
    assert result["approval_status"] == "rejected" and "need photos" in tool_results(result)[0]
    assert store.get_refund("1002") is None


def test_approved_refund(tmp_path):
    graph, store = make(tmp_path, say("refund_agent"),
                        call("process_refund", order_id="1002", reason="faulty"), say("Done."))
    ask(graph, "refund 1002")
    graph.invoke(Command(resume={"approved": True}), CFG)
    assert store.get_refund("1002")["amount"] == 8200
    assert store.add_refund("1002", 8200, "again") is False


@pytest.mark.parametrize("agent,action,order_id,expected", [
    ("refund_agent", "process_refund", "1003", "outside"),
    ("order_agent", "cancel_order", "2002", "No such order"),   # another customer's order
    ("policy_agent", "cancel_order", "1001", "not available"),  # wrong agent
])
def test_invalid_requests_never_reach_a_human(tmp_path, agent, action, order_id, expected):
    graph, store = make(tmp_path, say(agent), call(action, order_id=order_id, reason="x"), say("No."))
    result = ask(graph, "do it")
    assert "__interrupt__" not in result and expected in tool_results(result)[0]


def test_web_flow(tmp_path, monkeypatch):
    graph, store = make(tmp_path, say("order_agent"), call("cancel_order", order_id="1001"), say("Cancelled."))
    monkeypatch.setattr(web, "services", lambda: (graph, store))
    monkeypatch.setenv("STAFF_PASSWORD", "pw")
    client = TestClient(web.app)
    body = {"customer_id": "C001", "thread_id": "web-thread-1", "message": "cancel 1001"}
    pending = client.post("/api/chat", json=body).json()["pending"]
    assert client.post("/api/chat", json=body).status_code == 409
    assert client.get("/api/thread/web-thread-1?customer_id=C002").status_code == 403
    assert client.get("/api/staff/pending").status_code == 401
    decision = {"thread_id": "web-thread-1", "tool_call_id": pending["tool_call_id"], "approved": True}
    headers = {"X-Staff-Password": "pw"}
    assert client.post("/api/staff/decision", json=decision, headers=headers).status_code == 200
    assert client.post("/api/staff/decision", json=decision, headers=headers).status_code == 409
    assert client.get("/api/staff/pending", headers=headers).json() == {}
    assert store.get_order("1001")["status"] == "cancelled"


def test_poll_during_approval_waits_for_the_reply(tmp_path, monkeypatch):
    graph, store = make(tmp_path, say("order_agent"), call("cancel_order", order_id="1001"))
    started, cancel = threading.Event(), store.cancel_order

    def slow_cancel(order_id):
        started.set()
        time.sleep(0.5)
        return cancel(order_id)

    store.cancel_order = slow_cancel
    monkeypatch.setattr(web, "services", lambda: (graph, store))
    monkeypatch.setenv("STAFF_PASSWORD", "pw")
    client = TestClient(web.app)
    body = {"customer_id": "C001", "thread_id": "web-thread-2", "message": "cancel 1001"}
    pending = client.post("/api/chat", json=body).json()["pending"]
    decision = {"thread_id": "web-thread-2", "tool_call_id": pending["tool_call_id"], "approved": True}
    approve = threading.Thread(target=client.post, args=("/api/staff/decision",),
                               kwargs={"json": decision, "headers": {"X-Staff-Password": "pw"}})
    approve.start()
    assert started.wait(5)
    seen = client.get("/api/thread/web-thread-2?customer_id=C001").json()
    approve.join()
    assert seen["messages"][-1]["text"] == "Approved. Order 1001 is cancelled."


def test_staff_can_add_an_order_and_it_needs_approval(tmp_path, monkeypatch):
    graph, store = make(tmp_path, say("order_agent"), call("cancel_order", order_id="3003"))
    monkeypatch.setattr(web, "services", lambda: (graph, store))
    monkeypatch.setenv("STAFF_PASSWORD", "pw")
    client = TestClient(web.app)
    order = {"customer_id": "C001", "item": "Keyboard", "amount": 4500, "status": "processing"}
    assert client.post("/api/staff/orders", json=order).status_code == 401
    added = client.post("/api/staff/orders", json=order, headers={"X-Staff-Password": "pw"})
    assert added.json() == {"order_id": "3003"}
    body = {"customer_id": "C001", "thread_id": "web-thread-3", "message": "cancel 3003"}
    assert client.post("/api/chat", json=body).json()["pending"]["order_id"] == "3003"


@pytest.mark.parametrize("approved,expected", [(True, "is cancelled"), (False, "rejected your cancel order")])
def test_outcome_message_does_not_depend_on_the_model(tmp_path, approved, expected):
    graph, _ = make(tmp_path, say("order_agent"), call("cancel_order", order_id="1001"))
    ask(graph, "cancel 1001")
    result = graph.invoke(Command(resume={"approved": approved}), CFG)  # no model reply is scripted
    assert expected in result["messages"][-1].content


@pytest.mark.parametrize("answer", ["3002", "order 3002", "#3002"])
def test_order_number_stays_with_the_agent_that_asked(tmp_path, answer):
    graph, _ = make(tmp_path, say("order_agent"), say("Which order?"), call("cancel_order", order_id="3002"))
    ask(graph, "cancel my order", "C003")
    result = ask(graph, answer, "C003")  # no supervisor reply is scripted for this turn
    assert result["next_agent"] == "order_agent" and result["__interrupt__"]


def test_refund_request_is_never_left_with_the_order_agent(tmp_path):
    graph, _ = make(tmp_path, say("order_agent"), say("Which order?"),
                    call("process_refund", order_id="1002", reason="faulty"))
    assert ask(graph, "refund my order")["next_agent"] == "refund_agent"
    result = ask(graph, "1002")
    assert result["next_agent"] == "refund_agent" and result["__interrupt__"]


@pytest.mark.parametrize("first,agent,tool,order_id", [
    ("refund my order", "refund_agent", "process_refund", "1002"),
    ("I want to cancel my order", "order_agent", "cancel_order", "1001"),
])
def test_clear_requests_are_routed_even_if_the_model_picks_wrong(tmp_path, first, agent, tool, order_id):
    graph, _ = make(tmp_path, say("policy_agent"), say("Which order?"), call(tool, order_id=order_id, reason="x"))
    assert ask(graph, first)["next_agent"] == agent
    result = ask(graph, order_id)
    assert result["next_agent"] == agent and result["__interrupt__"]


@pytest.mark.parametrize("text", ["refund policy?", "how do refunds work", "how can I cancel an order"])
def test_policy_questions_are_not_forced_to_an_action_agent(tmp_path, text):
    graph, _ = make(tmp_path, say("policy_agent"), say("Here is the policy."))
    assert ask(graph, text)["next_agent"] == "policy_agent"




def test_final_sale_and_shipped_rules(tmp_path):
    from support.tools import cancel_problem, refund_problem

    store = SqliteStore(tmp_path / "s.sqlite")
    assert "Final sale" in refund_problem(store, store.get_order("2003"))
    assert "only processing" in cancel_problem(store, store.get_order("2001"))