"""Generate responses for demonstration; these are not observations of people."""
import csv
import math
import random
from scripts.config import DATA, LABEL, N_ITEMS, N_STUDENTS, SEED, ensure_directories

def generate() -> tuple[list[str], list[list[object]]]:
    rng = random.Random(SEED)
    # Four correlated simulated abilities; six items primarily reflect each one.
    difficulty = [-1.5 + 3*j/(N_ITEMS-1) + rng.gauss(0, .15) for j in range(N_ITEMS)]
    rows = []
    for i in range(N_STUDENTS):
        # A shared normal component induces correlation 0.25 among four abilities.
        shared = rng.gauss(0, 1)
        theta = [.5*shared + math.sqrt(.75)*rng.gauss(0, 1) for _ in range(4)]
        general = sum(theta)/4
        responses = []
        for j in range(N_ITEMS):
            eta = 1.15*theta[j//6] + .20*general - difficulty[j]
            probability = 1/(1+math.exp(-eta))
            responses.append(int(rng.random() < probability))
        rows.append([f"SYN_{i+1:04d}", *responses])
    return ["synthetic_student_id", *[f"ITEM_{j+1:02d}" for j in range(N_ITEMS)]], rows

def main() -> None:
    ensure_directories()
    header, rows = generate()
    with (DATA / "synthetic_responses.csv").open("w", newline="") as handle:
        csv.writer(handle).writerows([header, *rows])
    (DATA / "README.md").write_text(
        f"# {LABEL}\n\nGenerated with seed {SEED}. IDs and responses are wholly synthetic; "
        "they contain no PII and are not real-study results.\n"
    )
    print(f"{LABEL}: wrote {len(rows)} simulated rows")

if __name__ == "__main__":
    main()
