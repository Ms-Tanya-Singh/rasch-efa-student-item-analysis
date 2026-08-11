"""Create a blank, human-reviewed skill-mapping template for future real items."""
import pandas as pd
from scripts.config import OUTPUTS, LABEL, ensure_directories

def main() -> None:
    ensure_directories()
    strongest = pd.read_csv(OUTPUTS / "strongest_loadings.csv")
    template = strongest[["scope", "factor", "rank", "item", "loading"]].copy()
    template.insert(0, "label", LABEL)
    template["real_question_text_or_secure_reference"] = ""
    template["proposed_mathematical_skill"] = ""
    template["rationale"] = ""
    template["reviewer"] = ""
    template["review_status"] = "NOT REVIEWED"
    template.to_csv(OUTPUTS / "skill_mapping_template.csv", index=False)

if __name__ == "__main__":
    main()

