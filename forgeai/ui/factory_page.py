"""Agent Factory Streamlit view."""

from __future__ import annotations

import json
from typing import Any

import streamlit as st

from forgeai.ui.api_client import APIError, ForgeAIAPI


def render_factory_page(api: ForgeAIAPI) -> None:
    st.title("Agent Factory")
    st.caption("Turn a brief and trusted reference documents into an evaluated agent.")
    _render_new_run(api)

    run_id = st.session_state.get("factory_run_id")
    if run_id:
        st.divider()
        _render_run(api, run_id)


def _render_new_run(api: ForgeAIAPI) -> None:
    with st.form("factory-create-form", clear_on_submit=False):
        brief = st.text_area(
            "Agent brief",
            placeholder="Describe the agent's purpose, audience, and what it should refuse.",
            height=130,
        )
        files = st.file_uploader(
            "Reference documents",
            type=["pdf", "txt", "md", "csv"],
            accept_multiple_files=True,
            help="Upload one or more PDF, text, Markdown, or CSV files.",
        )
        submitted = st.form_submit_button(
            "Build and evaluate agent",
            type="primary",
            use_container_width=True,
        )

    if not submitted:
        return
    if not brief.strip():
        st.error("Enter a brief before starting a factory run.")
        return
    if not files:
        st.error("Upload at least one reference document.")
        return
    uploads = [(item.name, item.getvalue()) for item in files]
    with st.spinner("Starting the factory run and preparing intake..."):
        try:
            record = api.start_factory(brief.strip(), uploads)
        except APIError as exc:
            st.error(str(exc))
            return
    st.session_state["factory_run_id"] = record["id"]
    st.session_state["factory_run"] = record
    st.rerun()


def _render_run(api: ForgeAIAPI, run_id: str) -> None:
    record = st.session_state.get("factory_run")
    with st.spinner("Refreshing factory run..."):
        try:
            record = api.get_run(run_id)
        except APIError as exc:
            st.error(str(exc))
            return
    st.session_state["factory_run"] = record

    status = record.get("status", "unknown")
    st.subheader("Current run")
    st.code(run_id, language=None)
    if status == "completed":
        st.success("Factory run completed")
    elif status == "failed":
        st.error(record.get("error") or "Factory run failed.")
    elif status == "awaiting_answers":
        st.info("Answer the intake questions to continue.")
    else:
        st.info(f"Run status: {status}")
    st.caption(f"Last updated: {record.get('updated_at', 'unknown')}")

    if status == "awaiting_answers":
        _render_intake(api, record)
    result = record.get("result")
    if result:
        _render_result(result)

    if status not in {"completed", "failed"}:
        if st.button("Refresh run status", key=f"refresh-{run_id}"):
            st.rerun()


def _render_intake(api: ForgeAIAPI, record: dict[str, Any]) -> None:
    questions = record.get("questions") or []
    with st.form(f"factory-answers-{record['id']}"):
        answers = {}
        for index, question in enumerate(questions):
            answers[question] = st.text_area(
                question,
                key=f"answer-{record['id']}-{index}",
                height=80,
            )
        submitted = st.form_submit_button(
            "Submit answers and continue",
            type="primary",
            use_container_width=True,
        )
    if not submitted:
        return
    with st.spinner("Continuing the factory run. Evaluation may take a few minutes..."):
        try:
            result = api.submit_answers(record["id"], answers)
        except APIError as exc:
            st.error(str(exc))
            return
    st.session_state["factory_run"] = result
    st.rerun()


def _render_result(result: dict[str, Any]) -> None:
    requirements = result.get("requirements") or {}
    agent = result.get("agent")
    eval_set = result.get("eval_set")
    scorecards = result.get("scorecards") or []
    iterations = result.get("iterations") or []

    with st.expander("Groundability results", expanded=True):
        topics = requirements.get("groundability") or []
        if not topics:
            st.write("No must-answer topics were checked.")
        for topic in topics:
            if topic.get("status") == "supported":
                st.success(f"Supported: {topic.get('topic')}")
                if topic.get("quote"):
                    st.caption(f"{topic.get('source')}: “{topic['quote']}”")
            else:
                st.warning(f"Unsupported: {topic.get('topic')} — {topic.get('reason', '')}")
        if requirements.get("stop_reason"):
            st.error(requirements["stop_reason"])

    if not agent:
        st.info("No agent was generated for this run.")
        _render_report(result.get("report_markdown"))
        return

    st.subheader("Generated agent")
    left, right = st.columns(2)
    with left:
        st.markdown(f"**{agent.get('name', 'Agent')}**")
        st.caption("Attached tools")
        tools = agent.get("tools") or []
        st.write(", ".join(tools) if tools else "No tools attached")
        st.caption("Must answer")
        st.write(", ".join(agent.get("must_answer") or []) or "—")
        st.caption("Must refuse")
        st.write(", ".join(agent.get("must_refuse") or []) or "—")
    with right:
        retrieval = agent.get("retrieval") or {}
        st.caption("RAG configuration")
        st.json(retrieval)
        with st.expander("Full agent configuration"):
            st.json(agent)

    if eval_set:
        cases = eval_set.get("cases") or []
        st.subheader("Evaluation set")
        st.write(f"{len(cases)} generated cases")
        with st.expander("View generated cases"):
            st.dataframe(
                [
                    {
                        "id": case.get("id"),
                        "type": case.get("type"),
                        "question": case.get("question"),
                        "expected_behavior": case.get("expected_behavior"),
                    }
                    for case in cases
                ],
                use_container_width=True,
                hide_index=True,
            )

    st.subheader("Scorecards")
    if scorecards:
        st.dataframe(
            [
                {
                    "iteration": card.get("iteration"),
                    "deterministic": (
                        f"{card.get('deterministic_passes', 0)}/{card.get('total', 0)}"
                    ),
                    "pass rate": f"{card.get('pass_rate', 0):.1%}",
                    "judge passes": (
                        f"{card.get('judge_passes', 0)}/{card.get('judge_ran', 0)}"
                        if card.get("judge_ran")
                        else "Not run"
                    ),
                    "disagreements": card.get("disagreements", 0),
                    "failure categories": json.dumps(card.get("by_category") or {}),
                }
                for card in scorecards
            ],
            use_container_width=True,
            hide_index=True,
        )
        with st.expander("Detailed case verdicts"):
            selected = st.selectbox(
                "Scorecard iteration",
                options=range(len(scorecards)),
                format_func=lambda index: f"Iteration {scorecards[index].get('iteration')}",
                key="scorecard-detail-selection",
            )
            st.json(scorecards[selected].get("verdicts") or [])
    else:
        st.info("No scorecard was produced.")

    st.subheader("Optimization history")
    if iterations:
        for item in iterations:
            after = item.get("score_after")
            after_text = "Not re-measured" if after is None else f"{after:.1%}"
            with st.expander(
                f"Iteration {item.get('iteration')}: {item.get('category')} — "
                f"{item.get('pass_before')}/{item.get('total')} → {after_text}"
            ):
                st.write(f"**Change:** {item.get('what_changed')}")
                st.write(f"**Reason:** {item.get('why')}")
                st.write(f"**Cases:** {', '.join(item.get('case_ids') or []) or '—'}")
    else:
        st.write("No optimization changes were needed or recorded.")

    _render_report(result.get("report_markdown"))


def _render_report(report: str | None) -> None:
    if report:
        with st.expander("Final report"):
            st.markdown(report)
