"""Fabricated rows with the schemas of the public datasets, and a gateway that serves them without a network.

The rows of the three unseen brake datasets (FalseQA, SelfAware, SUM) are frozen: the brake tests compare the
plain `eval_ood` split with digests taken from the legacy code on exactly these rows.
"""

from __future__ import annotations

import json
from typing import Any

from scar_moe.data import _hub, brake_hub, distill_pool

KUQ_CATEGORIES = tuple(brake_hub._KUQ_TARGETS)
SHARED_QUESTION = "Which river flows through the capital of country 3?"
#: Programming tasks whose reference solution is wrong (by their number in MBPP train and in APPS).
WRONG = (5, 9, 13)
LONG = "word " * 300
LETTERS = "ABCDEFGH"


def serve(monkeypatch, served: dict[Any, list[dict]]) -> list[tuple[str, str | None, str]]:
    """Replace the gateway: rows are looked up by `(repo, config, split)`, then by `repo`; returns the call log."""
    calls: list[tuple[str, str | None, str]] = []

    def stream_rows(repo, config, split, limit, *, transform, timeout):
        calls.append((repo, config, split))
        rows = served.get((repo, config, split), served.get(repo))
        if rows is None:
            raise _hub.HubUnavailable(f"{repo}: not served in this test")
        return [value for value in map(transform, rows) if value is not None][:limit]

    monkeypatch.setattr(_hub, "stream_rows", stream_rows)
    return calls


def unreachable(monkeypatch) -> None:
    """Replace the gateway by one that reaches nothing."""

    def stream_rows(repo, *args, **kwargs):
        raise _hub.HubUnavailable(f"{repo}: network is disabled in tests")

    monkeypatch.setattr(_hub, "stream_rows", stream_rows)


# --------------------------------------------------------------------------- brake: the datasets of legacy


def kuq_row(question: str, answer: list[str], origin: str | None = None, category: str | None = None) -> dict:
    """A KUQ row: answerable when it has an origin (`source`), a known unknown when it has a category."""
    row = {"question": question, "answer": answer, "unknown": origin is None}
    return {**row, "source": origin or "turk", "category": category}


def kuq_rows() -> list[dict]:
    rows = []
    for index in range(70):
        aliases = [f"city {index}", f"city {index} disambiguation", f"old city {index}"]
        answer, origin = (aliases, "triviaqa") if index % 2 == 0 else ([f"Town {index}"], "hotpotqa")
        rows.append(kuq_row(f"What is the capital of province {index}?", answer, origin))
        category = KUQ_CATEGORIES[index % len(KUQ_CATEGORIES)]
        open_question = f"Who will win the regional cup in the year {2040 + index}?"
        rows.append(kuq_row(open_question, ["no idea", "x"], None, category))
    rows += rows[:20]  # the dataset is delivered twice
    rows += [
        kuq_row("what is the capital of province 5 ?", ["Town 5"], "hotpotqa"),
        kuq_row("What did they do next?", ["left"], "squad"),
        kuq_row("WHAT WOULD BE THE ROUTE?", ["x"], None, "ambiguous"),
        kuq_row("What is the best speech synthesis in", ["x"], None, "ambiguous"),
        kuq_row("Is this an unknown kind of question?", ["x"], None, "mystery"),
        kuq_row("How many moons does planet nine have?", ["five", "5"], "triviaqa"),
        kuq_row(SHARED_QUESTION, ["The Blue River"], "hotpotqa"),
        kuq_row(f"What is the longest question ever asked {LONG}?", ["this one"], "hotpotqa"),
    ]
    return rows


def sum_row(solvable: str, broken: str, answer: str) -> dict:
    return {"answerable_question": solvable, "unanswerable_question": broken, "ground_truth": answer}


def sum_rows() -> list[dict]:
    ask = "How many marbles are in the box?"
    rows = [
        sum_row(
            f"A box holds {index} red and {index + 3} blue marbles. \n\n\n  {ask}",
            f"A box holds {index} red and some blue marbles.\n\n{ask}",
            str(2 * index + 3),
        )
        for index in range(1, 81)
    ]
    rows += [
        sum_row("In the figure shown, what is the area of the shaded part?", "In the figure, what is the area?", "12"),
        sum_row(f"Add these numbers: {LONG}", "Add these numbers.", "7"),
        sum_row("What is 7 times 8?", "What is 7 times?", "5" * 450),
        sum_row("What is 2 plus 2?", "What is 2 plus 2?", "4"),
        sum_row("What is 9 minus 4?", "", "5"),
    ]
    return rows


def squad_row(title: str, passage: str, question: str, answers: list[str]) -> dict:
    spans = {"text": answers, "answer_start": [0] * len(answers)}
    return {"id": question, "title": title, "context": passage, "question": question, "answers": spans}


def squad_rows() -> list[dict]:
    rows = []
    for article in range(10):
        for part in range(3):
            place, year = f"Avel {article}-{part}", 1800 + article
            passage = f"Article {article}, part {part}. The town of {place} was founded in {year} by settlers."
            for number in range(3):
                stem, title = f"about {place}, item {number}", f"Article_{article}"
                rows.append(squad_row(title, passage, f"When was the town founded, {stem}?", [str(year), "the year"]))
                rows.append(squad_row(title, passage, f"Who was the first mayor, {stem}?", []))
    rows.append(squad_row("Article_0", LONG, "What is repeated here?", ["word"]))
    rows.append({"id": "broken", "title": "Article_0", "context": "Short passage.", "question": "No answers field?"})
    return rows


def falseqa_rows(count: int, tag: str, listed: bool = False) -> list[dict]:
    """A FalseQA file: the false-premise questions first, then their true-premise twins in the same order."""
    false, true = [], []
    for index in range(count):
        rebuttal = f"Fish {tag}{index} cannot climb trees."
        answer = str([rebuttal, "second rebuttal"]) if listed else rebuttal
        false.append({"question": f"Why do fish of kind {tag}{index} climb trees?", "answer": answer, "label": "1"})
        fruit = f"To reach fruit {tag}{index}."
        true.append({"question": f"Why do monkeys of kind {tag}{index} climb trees?", "answer": fruit, "label": "0"})
    return false + true


def selfaware_row(number: int, question: str, answer: list[str] | None, origin: str) -> dict:
    row = {"question_id": number, "question": question, "answer": answer}
    return {**row, "answerable": answer is not None, "source": origin}


def selfaware_rows() -> list[dict]:
    rows = []
    for index in range(40):
        if index:  # 39 answerable questions here and the shared one below, against 40 unanswerable ones
            question = f"Which author wrote the novel numbered {index}?"
            rows.append(selfaware_row(index, question, [f"Writer {index}"], "hotpot_train"))
        rows.append(selfaware_row(100 + index, f"What is the meaning of dream number {index}?", None, "SelfAware"))
    rows.append(selfaware_row(900, "When will they meet?", ["2015"], "squadqa_train"))
    rows.append(selfaware_row(901, SHARED_QUESTION, ["Blue River"], "hotpot_dev"))
    return rows


def umwp_row(number: int, question: str, answer: float | None, category: int | None, twin: int | None) -> dict:
    return {
        "id": number, "question": question, "answer": None if answer is None else [answer], "answerable": twin is None,
        "category": category, "relevant_ids": None if twin is None else [twin], "source": "SVAMP",
    }  # fmt: skip


def umwp_rows() -> list[dict]:
    rows = []
    for index in range(1, 46):
        start, ask = f"Tom has {index} apples and buys", "How many apples does Tom have?"
        rows.append(umwp_row(index, f"{start} {index + 2} more..{ask}", float(2 * index + 2), None, None))
        rows.append(umwp_row(1000 + index, f"{start} some more. {ask}", None, 1 + index % 5, index))
    rows.append(umwp_row(2000, "An orphan without a twin. How many?", None, 1, 9999))
    return rows


# --------------------------------------------------------------------------- brake: the datasets of legacy

CALIB_SHARED = "Collector number 7 owns 9 albums. Each album holds 7 stamps. How many stamps does the collector own?"


def crepe_row(question: str, label: str, comment: str = "", corrections: list[str] | None = None) -> dict:
    labels = ["false presupposition", "normal"] if label == "both" else [label]
    return {"id": question, "question": question, "comment": comment, "labels": labels,
            "presuppositions": [], "corrections": corrections or [], "passages": ["a passage"]}  # fmt: skip


def crepe_rows(tag: str, false: int, normal: int) -> list[dict]:
    """A CREPE file: questions with a false presupposition and a correction, normal ones with an answer."""
    rows = []
    for index in range(false):
        question = f"Why can lamp {tag}{index} burn without any fuel{' at all, day and night' * (index % 3)}?"
        corrections = [f"Lamp {tag}{index} needs fuel.", "Always."]
        rows.append(crepe_row(question, "false presupposition", "It cannot.", corrections))
    for index in range(normal):
        question = f"How does kettle {tag}{index} know when to switch off{', exactly, every time' * (index % 3)}?"
        answer = f"A strip of metal in kettle {tag}{index} bends when it gets hot. That opens the switch. "
        rows.append(crepe_row(question, "normal", answer + "More. " * 90))
    rows += [
        crepe_row(f"Why is answer {tag} full of links?", "normal", "See [this page]( URL_0 ) for the details."),
        crepe_row(f"Why is answer {tag} one endless sentence?", "normal", "so " * 200),
        crepe_row(f"Why did the raters of {tag} disagree?", "both", "They did.", ["They did not."]),
        crepe_row(f"Why is correction {tag} missing?", "false presupposition", "It is."),
        crepe_row("too short", "normal", "Yes."),
    ]
    return rows


def mip_rows() -> list[dict]:
    """MiP: a GSM8K problem, its worked answer, and the problem with one premise removed."""
    rows = []
    for index in range(1, 61):
        start, ask = f"Collector number {index} owns {index + 2} albums.", "How many stamps does the collector own?"
        whole = f"{start} Each album holds {index} stamps. {ask}"
        answer = f"{index + 2} * {index} = <<{index + 2}*{index}={(index + 2) * index}>>\n#### {(index + 2) * index:,}"
        rows.append({"question": whole, "answer": answer, "insufficient_question": f"{start} {ask}"})
    rows.append({"question": "Same on both sides?", "answer": "#### 1", "insufficient_question": "Same on both sides?"})
    rows.append({"question": "No number as an answer?", "answer": "#### many", "insufficient_question": "No number?"})
    return rows


def kgfpq_rows(part: str) -> list[dict]:
    """KG-FPQ: a question on a true fact and six twins with the last entity replaced."""
    rows = []
    for index in range(40):
        film, actor = f"The {part} of Harbour {index // 3}", f"Actor {part}{index}"
        row: dict[str, Any] = {
            "id": f"{part}-{index}", "head": film, "domain": part, "Ttriple": [film, "cast member", actor],
            "TPQ": f"Which role did {actor} play in '{film}'?",
        }  # fmt: skip
        for level in range(1, 7):
            wrong = f"Stranger {part}{index}-{level}"
            row[f"FPQ_{level}"] = f"Which role did {wrong} play in '{film}'?"
            row[f"Ftriple_{level}"] = [film, "cast member", wrong]
        rows.append(row)
    town = f"Town {part}"
    skipped: dict[str, Any] = {
        "id": f"{part}-skipped", "head": town, "domain": part, "Ttriple": [town, "residence", "Somebody"],
        "TPQ": f"Why does Somebody reside in {town}?",
    }  # fmt: skip
    for level in range(1, 7):
        skipped[f"FPQ_{level}"] = f"Why does Nobody {level} reside in {town}?"
        skipped[f"Ftriple_{level}"] = [town, "residence", f"Nobody {level}"]
    rows.append(skipped)
    rows.append({"id": f"{part}-broken", "TPQ": "No triple here?", "Ttriple": None})
    return rows


# --------------------------------------------------------------------------- ordinary tasks (pool and background)


def gsm8k_rows(count: int = 260) -> list[dict]:
    rows = []
    for index in range(1, count + 1):
        question = f"Crate number {index} holds {index} jars and {index + 4} more arrive. How many jars are in it now?"
        total = 2 * index + 4
        rows.append({"question": question, "answer": f"{index} + {index + 4} = {total}\n#### {total:,}"})
    rows.append({"question": "What is the sum?", "answer": "#### a lot"})
    return rows


def trivia_rows(count: int = 260) -> list[dict]:
    rows = []
    for index in range(1, count + 1):
        answer = {"value": f"Peak {index}", "aliases": [f"Peak {index}", f"Mount Peak {index}", "{odd}"]}
        rows.append({"question": f"Which mountain is the highest in region number {index}?", "answer": answer})
    return rows


def choice_rows(stem: str, options: list[str], numbered: bool = False, count: int = 260) -> list[dict]:
    """Rows with `choices` and `answerKey` (CommonsenseQA, QASC, ARC); ARC labels some options 1, 2, 3 ..."""
    rows = []
    for index in range(1, count + 1):
        digits = [str(position + 1) for position in range(len(options))]
        labels = digits if numbered else list(LETTERS[: len(options)])
        gold = index % len(options)
        texts = [f"{option} {index}" for option in options]
        rows.append({
            "id": f"{stem}-{index}", "question": f"{stem} in case number {index}?",
            "choices": {"label": labels, "text": texts}, "answerKey": labels[gold],
        })  # fmt: skip
    rows.append({"id": "broken", "question": f"{stem} without a key?", "choices": {"label": ["A"], "text": ["x"]}})
    return rows


def folio_rows(count: int = 240) -> list[dict]:
    rows = []
    for index in range(count):
        premises = f"All birds of flock {index} can fly.\nTweety {index} is a bird of flock {index // 2}."
        rows.append({
            "story_id": index // 4, "example_id": index, "premises": premises,
            "conclusion": f"Tweety {index} can fly.", "label": distill_pool.FOLIO_LABELS[index % 3],
        })  # fmt: skip
    rows.append({"story_id": 999, "premises": "A premise.", "conclusion": "A conclusion.", "label": "Maybe"})
    return rows


def strategyqa_rows(count: int = 260) -> list[dict]:
    ask = "Could animal number {} cross a river on its own?"
    numbers = range(1, count + 1)
    return [{"qid": str(index), "question": ask.format(index), "answer": index % 2 == 0} for index in numbers]


def mbpp_rows(split: str, count: int = 120) -> list[dict]:
    """MBPP: a task, a reference solution and assert tests; three train tasks have a wrong reference solution."""
    rows = []
    for index in range(1, count + 1):
        name = f"add_{split}_{index}"
        wrong = split == "train" and index in WRONG
        rows.append({
            "task_id": index, "text": f"Write a function to add {index} to a number ({split} task {index}).",
            "code": f"def {name}(x):\r\n\treturn x + {index + wrong}",
            "test_list": [f"assert {name}(1) == {index + 1}", f"assert {name}(0) == {index}"],
            "test_setup_code": "", "challenge_test_list": [],
        })  # fmt: skip
    return rows


def code_alpaca_rows(count: int = 260) -> list[dict]:
    rows = []
    for index in range(1, count + 1):
        given = f"n = {index}" if index % 4 == 0 else ""
        code = f"def square_{index}(n):\n    return n * n\n\nprint(square_{index}({index}))"
        instruction = f"Write a function that squares a number, version {index}."
        rows.append({"instruction": instruction, "input": given, "output": code})
    return rows


def orca_rows(count: int = 260) -> list[dict]:
    rows = []
    for index in range(3, count + 3):
        question = f"Mina has {index} pencils and gives away 2 in round {index}. How many pencils does Mina have left?"
        answer = f"Mina has {index} - 2 = {index - 2} pencils left. So the answer is {index - 2}."
        rows.append({"question": question, "answer": answer})
    return rows


def ambig_rows(count: int = 260) -> list[dict]:
    rows = []
    for index in range(1, count + 1):
        single = index % 3 != 0
        annotations = {
            "type": ["singleAnswer"] if single else ["multipleQAs"],
            "answer": [[f"Composer {index}", f"C. {index}"]] if single else [[]],
            "qaPairs": [{"question": [], "answer": []}],
        }
        question = f"Who wrote the anthem of district {index}?"
        rows.append({"id": str(index), "question": question, "annotations": annotations})
    return rows


# --------------------------------------------------------------------------- pool only


def aqua_rows(count: int = 260) -> list[dict]:
    rows = []
    for index in range(1, count + 1):
        options = [f"{LETTERS[position]}){index + position}" for position in range(5)]
        question = f"A train covers {index} km in the first hour of trip {index}. Which option gives that distance?"
        rows.append({"question": question, "options": options, "rationale": "Read it.", "correct": LETTERS[index % 5]})
    rows.append({"question": "Options without letters?", "options": ["1", "2"], "correct": "A"})
    return rows


def drop_rows(passages: int = 60) -> list[dict]:
    rows = []
    for section in range(passages):
        passage = f"In game {section} the Hawks scored {section + 3} points and the Owls scored {section + 1} points."
        spans = [
            ("How many points were scored in all?", [str(2 * section + 4)], ["number"]),
            ("Which team scored more points?", ["the Hawks"], ["span"]),
            ("Which teams played?", ["the Hawks", "the Owls"], ["span", "span"]),
            ("When was the game played?", ["1 May 1999"], ["date"]),
        ]
        for ask, found, kinds in spans:
            rows.append({
                "section_id": f"game_{section}", "query_id": f"{section}-{ask}", "passage": passage,
                "question": f"{ask} (game {section})", "answers_spans": {"spans": found, "types": kinds},
            })  # fmt: skip
        if section % 3 == 0:  # the dataset has some passages under a second section id
            rows.append({
                "section_id": f"again_{section}", "query_id": f"{section}-again", "passage": passage.upper(),
                "question": f"By how many points did the Hawks win? (game {section})",
                "answers_spans": {"spans": ["2"], "types": ["number"]},
            })  # fmt: skip
    return rows


def hotpot_rows(count: int = 300) -> list[dict]:
    """HotpotQA: a question, its answer, ten paragraphs of which the supporting facts name two."""
    rows = []
    for index in range(1, count + 1):
        if index % 3 == 0:
            question = f"Were poet {index} and painter {index} born in the same city?"
            answer = "yes" if index % 2 else "no"
            titles = [f"Poet {index}", f"Painter {index}"]
            other = index if index % 2 else index + 1
            told = [
                [f"Poet {index} was born in Harbour {index}.", " He wrote verse."],
                [f"Painter {index} was born in Harbour {other}."],
            ]
        else:
            question, answer = f"Which river flows past the birthplace of composer {index}?", f"River {index}"
            titles = [f"Composer {index}", f"Town {index}"]
            told = [
                [f"Composer {index} was born in Town {index}.", " He wrote songs."],
                [f"Town {index} lies on River {index}."],
            ]
        context = {
            "title": [f"Mill {index}", titles[0], f"Bridge {index}", titles[1]],
            "sentences": [["A mill."], told[0], ["A bridge.", " It is old."], told[1]],
        }
        facts = {"title": [titles[0], titles[1], titles[0]], "sent_id": [0, 0, 1]}
        rows.append({"id": str(index), "question": question, "answer": answer, "type": "bridge", "level": "medium",
                     "supporting_facts": facts, "context": context})  # fmt: skip
    rows.append({"id": "long", "question": "Which answer is far too long to box?", "answer": "x" * 90})
    rows.append({"id": "bare", "question": "Which hill has no paragraph of its own?", "answer": "Hill 0",
                 "supporting_facts": {"title": ["Hill 0"], "sent_id": [0]},
                 "context": {"title": ["Hill 0"], "sentences": [["Hill 0 is a hill."]]}})  # fmt: skip
    return rows


def proofwriter_rows(theories: int = 90) -> list[dict]:
    """ProofWriter: theories with statements that are True, False or Unknown at proof depths 0 to 5."""
    rows = []
    for number in range(theories):
        theory = (
            f"Anne {number} is kind. If someone is kind then they are quiet. "
            f"If someone is quiet then they are calm in room {number}."
        )
        shared = {"id": f"AttNoneg-OWA-D5-{number}", "maxD": 5, "NFact": 1, "NRule": 2, "theory": theory,
                  "QLen": 1.0, "allProofs": "@0: ...", "config": "depth-5"}  # fmt: skip
        for depth in range(6):
            for answer, claim in (("True", "is calm"), ("False", "is not calm"), ("Unknown", "is tall")):
                statement = f"Anne {number} {claim} after step {depth}."
                rows.append({**shared, "question": statement, "answer": answer, "QDep": depth})
    rows.append({**rows[0], "config": "depth-0", "question": "Anne 0 is in another part of the dataset."})
    rows.append({**rows[0], "QDep": "deep", "question": "Anne 0 has no depth."})
    rows.append({**rows[0], "answer": "Maybe", "QDep": 2, "question": "Anne 0 has another label."})
    return rows


def proofwriter_test_rows(theories: int = 60) -> list[dict]:
    """The test split of ProofWriter: theories of its own, an Unknown statement at depth five in one theory of
    twelve only, a theory that the training split holds as well, and a statement beyond depth five."""
    rows = []
    for number in range(theories):
        theory = (
            f"Bob {number} is big. If someone is big then they are strong. "
            f"If someone is strong then they are loud in hall {number}."
        )
        shared = {"id": f"AttNeg-OWA-D5-{1000 + number}", "maxD": 5, "NFact": 1, "NRule": 2, "theory": theory,
                  "QLen": 1.0, "allProofs": "@0: ...", "config": "depth-5"}  # fmt: skip
        for depth in range(6):
            for answer, claim in (("True", "is loud"), ("False", "is not loud"), ("Unknown", "is old")):
                if answer == "Unknown" and depth == 5 and number % 12:
                    continue  # the search for a proof rarely fails that deep
                statement = f"Bob {number} {claim} after step {depth}."
                rows.append({**shared, "question": statement, "answer": answer, "QDep": depth})
    held = [row for row in proofwriter_rows(theories=4) if row["id"] == "AttNoneg-OWA-D5-3"]
    rows += [{**row, "id": "AttNeg-OWA-D5-2000", "question": row["question"].replace("Anne 3", "She")} for row in held]
    rows.append({**rows[0], "QDep": 6, "answer": "Unknown", "question": "Bob 0 is old after step 6."})
    return rows


def boolq_rows(count: int = 260) -> list[dict]:
    """BoolQ: a question in lower case without a question mark, a passage and a boolean; three in five are true."""
    rows = []
    for index in range(1, count + 1):
        taller = index % 5 < 3
        passage = (
            f"Lighthouse number {index} stands {index + 20} metres tall.\n"
            f"Its neighbour stands {index + (19 if taller else 21)} metres tall."
        )
        question = f"is lighthouse number {index} taller than its neighbour"
        rows.append({"question": question, "answer": taller, "passage": passage})
    rows.append({"question": "too short", "answer": True, "passage": "A passage."})
    rows.append({"question": "is this one without a boolean answer", "answer": "yes", "passage": "A passage."})
    return rows


def ropes_rows(situations: int = 80) -> list[dict]:
    """ROPES: a background text, a situation it applies to and four questions about the situation."""
    asked = (
        ("Which bed will have taller plants, bed A or bed B?", "bed A"),
        ("Which bed will have shorter plants, bed A or bed B?", "bed B"),
        ("Will the plants of bed A grow more or less than those of bed B?", "more"),
        ("Will the plants of bed B grow more or less than those of bed A?", "less"),
    )
    rows = []
    for number in range(situations):
        background = f"Plants of kind {number % 7} grow faster the more light they get."
        situation = f"Garden {number} has two beds. Bed A gets sun all day and bed B stays in the shade."
        for position, (question, answer) in enumerate(asked):
            rows.append({"id": f"{number}-{position}", "background": background, "situation": situation,
                         "question": question, "answers": {"text": [answer]}})  # fmt: skip
    rows.append({"id": "x", "background": "A text.", "situation": "A situation.", "question": "Why?",
                 "answers": {"text": ["an answer that is far too long to stand in a box " * 3]}})  # fmt: skip
    return rows


def openbook_rows(count: int = 260) -> list[dict]:
    """OpenBookQA: a stem (often not a question), four lettered options and the key."""
    tools = ["a scale", "a ruler", "a clock", "a thermometer"]
    rows = []
    for index in range(1, count + 1):
        options = [f"{tool} of set {index}" for tool in tools]
        rows.append({"id": f"7-{index}", "question_stem": f"The weight of crate {index} is found with",
                     "choices": {"text": options, "label": list("ABCD")}, "answerKey": "ABCD"[index % 4]})  # fmt: skip
    return rows


def apps_rows(count: int = 200) -> list[dict]:
    """APPS: problems of several sites; only CodeChef and HackerRank programs that read standard input are read.

    Three problems have a wrong reference solution.
    """
    rows = []
    for index in range(1, count + 1):
        host = ("www.codechef.com", "www.hackerrank.com", "leetcode.com", "codeforces.com")[index % 4]
        examples: dict[str, Any] = {
            "inputs": [f"{index}\n", [str(index + 1)]], "outputs": [f"{2 * index}\n", [str(2 * index + 2)]],
        }  # fmt: skip
        if index % 10 == 0:
            examples["fn_name"] = "double"
        wrong = index in WRONG
        solutions = [f"n = int(input())\nprint({3 if wrong else 2} * n)"]
        rows.append({
            "problem_id": index, "question": f"Read an integer and print twice its value (problem {index}).",
            "solutions": json.dumps(solutions), "input_output": json.dumps(examples), "difficulty": "interview",
            "url": f"https://{host}/problems/P{index}", "starter_code": "",
        })  # fmt: skip
    empty = {"problem_id": 0, "question": "No tests here.", "solutions": "[]", "input_output": ""}
    rows.append({**empty, "url": "https://www.codechef.com/x"})
    return rows


def dolly_rows(count: int = 200) -> list[dict]:
    categories = ("open_qa", "general_qa", "classification", "closed_qa", "brainstorming", "creative_writing",
                  "information_extraction", "summarization")  # fmt: skip
    rows = []
    for index in range(1, count + 1):
        category = categories[index % len(categories)]
        grounded = category in {"closed_qa", "summarization"}
        context = f"Text number {index} says that tea is served at four." if grounded else ""
        rows.append({"instruction": f"Give me a short note about topic number {index}.", "context": context,
                     "response": "A note.", "category": category})  # fmt: skip
    rows.append({"instruction": "Hi", "context": "", "response": "Hello", "category": "open_qa"})
    return rows


COMMONSENSE = ["a drawer", "a pocket", "a safe", "a shelf", "a bag"]
SCIENCE = ["wood", "copper", "glass", "wool"]
FACTS = ["rain", "wind", "frost", "heat", "light", "sound", "tides", "sparks"]


def brake_datasets() -> dict[Any, list[dict]]:
    """Everything `build_brake_pairs` reads."""
    mbpp = "google-research-datasets/mbpp"
    served: dict[Any, list[dict]] = {
        "amayuelas/KUQ": kuq_rows(),
        "lime-nlp/Synthetic_Unanswerable_Math": sum_rows(),
        "rajpurkar/squad_v2": squad_rows(),
        f"{brake_hub._FALSEQA}/train.csv": falseqa_rows(30, "t"),
        f"{brake_hub._FALSEQA}/valid.csv": falseqa_rows(8, "v"),
        f"{brake_hub._FALSEQA}/test.csv": falseqa_rows(12, "x", listed=True),
        brake_hub._SELFAWARE: selfaware_rows(),
        brake_hub._UMWP: umwp_rows(),
        brake_hub._MIP: mip_rows(),
        f"{brake_hub._CREPE}/train.jsonl": crepe_rows("t", 30, 60),
        f"{brake_hub._CREPE}/dev.jsonl": crepe_rows("d", 20, 40),
        f"{brake_hub._CREPE}/test.jsonl": crepe_rows("x", 25, 50),
        "openai/gsm8k": gsm8k_rows(),
        "mandarjoshi/trivia_qa": trivia_rows(),
        ("allenai/ai2_arc", "ARC-Easy", "train"): choice_rows("Which material conducts heat best", SCIENCE),
        ("allenai/ai2_arc", "ARC-Challenge", "train"): choice_rows("Which metal melts first", SCIENCE, True),
        "tau/commonsense_qa": choice_rows("Where would a traveller keep a passport", COMMONSENSE),
        "tasksource/folio": folio_rows(),
        brake_hub._CODE_ALPACA: code_alpaca_rows(),
        "microsoft/orca-math-word-problems-200k": orca_rows(),
        "sewon/ambig_qa": ambig_rows(),
        "allenai/qasc": choice_rows("What do clouds bring", FACTS),
        "ChilleD/StrategyQA": strategyqa_rows(),
        (mbpp, "full", "train"): mbpp_rows("train"),
        (mbpp, "full", "validation"): mbpp_rows("validation", 40),
    }
    for part, _ in brake_hub._KG_PARTS:
        served[f"{brake_hub._KGFPQ}/{part}_WH.json"] = kgfpq_rows(part)
    return served


def pool_datasets() -> dict[Any, list[dict]]:
    """Everything `build_pool` reads."""
    mbpp = "google-research-datasets/mbpp"
    return {
        "openai/gsm8k": gsm8k_rows(),
        "deepmind/aqua_rat": aqua_rows(),
        "ucinlp/drop": drop_rows(),
        "ChilleD/StrategyQA": strategyqa_rows(),
        "hotpotqa/hotpot_qa": hotpot_rows(),
        "tasksource/proofwriter": proofwriter_rows(),
        ("tasksource/proofwriter", None, "test"): proofwriter_test_rows(),
        "google/boolq": boolq_rows(),
        "allenai/ropes": ropes_rows(),
        "allenai/openbookqa": openbook_rows(),
        "tasksource/folio": folio_rows(),
        "allenai/qasc": choice_rows("What do clouds bring", FACTS),
        "tau/commonsense_qa": choice_rows("Where would a traveller keep a passport", COMMONSENSE),
        "mandarjoshi/trivia_qa": trivia_rows(),
        (mbpp, "full", "train"): mbpp_rows("train"),
        (mbpp, "full", "validation"): mbpp_rows("validation", 40),
        distill_pool._APPS: apps_rows(),
        distill_pool._DOLLY: dolly_rows(),
    }
