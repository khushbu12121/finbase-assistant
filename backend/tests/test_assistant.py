import pytest
from conftest import FakeLLM

from app.assistant import Assistant, Turn, unsupported_numbers
from app.llm import LLMUnavailable

QUESTION = "What is the foreclosure charge on a personal loan before 24 months?"


def reply(answer, citations=(1,), status="answered"):
    return {"status": status, "answer": answer, "citations": list(citations)}


def ask(settings, index, *replies, question=QUESTION, history=None):
    llm = FakeLLM(*replies)
    return Assistant(settings, index, llm).ask(question, history), llm


def test_answer_has_sources_from_retrieved_chunks(settings, index):
    result, _ = ask(settings, index, reply("It is 3% of the outstanding principal."))
    assert result.status == "answered"
    assert result.sources[0]["id"] == result.retrieved[0].chunk.id


def test_invented_number_is_sent_back_once(settings, index):
    result, llm = ask(settings, index, reply("It is 4.75%."), reply("It is 3%."))
    assert result.answer == "It is 3%." and result.unverified_numbers == []
    assert "4.75" in llm.prompts[1]


def test_number_that_stays_unsupported_is_reported(settings, index):
    result, _ = ask(settings, index, reply("You pay 6,123."), reply("You pay 6,123."))
    assert result.unverified_numbers == ["6,123"]


def test_answer_without_valid_citation_is_not_shown(settings, index):
    result, _ = ask(settings, index, reply("It is 3%.", [99]), reply("It is 3%.", []))
    assert result.status == "not_found" and result.sources == []


def test_not_found_has_no_sources(settings, index):
    result, _ = ask(settings, index, reply("Not in the documents.", [1], "not_found"))
    assert result.status == "not_found" and result.sources == []


def test_nothing_similar_never_reaches_the_llm(settings, index):
    strict = settings.model_copy(update={"min_similarity": 0.9})
    result, llm = ask(strict, index, question="best pizza in town")
    assert result.status == "not_found" and llm.prompts == []


def test_follow_up_is_rewritten_before_search(settings, index):
    history = [Turn("user", "Tell me about the Luxe card fee"), Turn("assistant", "₹999 + GST")]
    result, llm = ask(settings, index, {"question": "How is the Luxe card annual fee waived?"},
                      reply("Spend more than ₹1,20,000."), question="How is it waived?", history=history)
    assert "Luxe" in result.search_question
    assert "Tell me about the Luxe card fee" in llm.prompts[0]


def test_an_outage_is_not_reported_as_missing_information(settings, index):
    weak = settings.model_copy(update={"weak_similarity": 1.0})
    result, _ = ask(weak, index, LLMUnavailable("quota"), LLMUnavailable("quota"))
    assert result.status == "unavailable"


def test_without_llm_passages_are_offered_but_not_as_an_answer(settings, index):
    result, _ = ask(settings, index, LLMUnavailable("quota"))
    assert result.status == "unavailable" and len(result.sources) == 3
    assert all(source["excerpt"] not in result.answer for source in result.sources)


@pytest.mark.parametrize("answer, evidence, expected", [
    ("₹15 lakh", "maximum ₹15,00,000", []),
    ("2%", "2.0% per month", []),
    ("1. First\n2. Second", "no numbers", []),
    ("₹500 and ₹600", "₹500", ["600"]),
])
def test_unsupported_numbers(answer, evidence, expected):
    assert unsupported_numbers(answer, evidence) == expected


POLICY = "3% before 24 months, plus 18% GST. Maximum age 60 years."


@pytest.mark.parametrize("answer, customer, expected", [
    ("3% of ₹2,00,000 = ₹6,000, GST at 18% = ₹1,080, total ₹7,080", "₹2,00,000 after 12 months", []),
    ("Total ₹7,080: 3% of ₹2,00,000 is ₹6,000 and 18% GST is ₹1,080", "₹2,00,000", []),
    ("57 + 5 = 62, above 60", "I am 57, 5 years", []),
    ("3% of ₹2,00,000 = ₹6,500", "₹2,00,000", ["6,500"]),
    ("You pay ₹6,000", "₹2,00,000", ["6,000"]),  # right, but no working shown
])
def test_shown_working_is_recalculated(answer, customer, expected):
    assert unsupported_numbers(answer, POLICY, customer) == expected
