from typing import List, Sequence

INSTRUCTIONS = [
    "You are a careful financial analyst. Use ONLY the evidence provided.",
    "Act as a meticulous equity analyst. Rely strictly on the listed evidence.",
    "You are an auditor answering from the provided filing excerpts only.",
]

FORMAT = ('Think step by step. Write each step on its own line as "Step k: ...". '
          'End with one line "Answer: <number>" (a plain number in the same units as the evidence).')

# (company, profit_y1, profit_y2, y1, y2)
_POOL = [
    ("Acme Corp", 120, 150, 2021, 2022),
    ("Beacon Ltd", 300, 270, 2020, 2021),
    ("Cobalt plc", 55, 80, 2022, 2023),
    ("Delta Inc", 410, 455, 2019, 2020),
    ("Ember SA", 90, 60, 2021, 2022),
]
# exemplar-set id -> indices into _POOL
EXEMPLAR_SETS = [[0, 1], [2, 3], [1, 4], [3, 0], [4, 2]]


def _exemplar(i: int) -> str:
    c, a, b, y1, y2 = _POOL[i]
    return (
        "Example:\nEvidence:\n"
        f"[1] {c} reported operating profit of {a} million in FY{y1}.\n"
        f"[2] {c} reported operating profit of {b} million in FY{y2}.\n"
        f"Question: What was the change in operating profit of {c} from FY{y1} to FY{y2}, in millions?\n"
        f"Step 1: Operating profit in FY{y1} was {a} million.\n"
        f"Step 2: Operating profit in FY{y2} was {b} million.\n"
        f"Step 3: The change is {b} - {a} = {b - a} million.\n"
        f"Answer: {b - a}\n"
    )


def exemplar_texts(set_id: int) -> List[str]:
    return [_exemplar(i) for i in EXEMPLAR_SETS[set_id % len(EXEMPLAR_SETS)]]


def build_prompt(question: str, evidence: Sequence[str], instr_id: int, exset_id: int) -> str:
    ev = "\n".join(f"[{i + 1}] {s}" for i, s in enumerate(evidence))
    ex = "\n".join(exemplar_texts(exset_id))
    return (f"{INSTRUCTIONS[instr_id % len(INSTRUCTIONS)]}\n\n{ex}\n"
            f"Evidence:\n{ev}\nQuestion: {question}\n{FORMAT}")
