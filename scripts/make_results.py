"""Write docs/results.md and its pictures from the saved results in `outputs/`.

Nothing is tested here. The results come from these scripts:
python scripts/test_motion.py > outputs/controller_tests/motion.txt
python scripts/test_grasping.py > outputs/controller_tests/grasping.txt
python scripts/test_grasping.py --held-back > outputs/controller_tests/grasping_held_back.txt
python scripts/test_tasks.py > outputs/controller_tests/tasks.txt
scripts/test_policy.py, scripts/test_instructions.py and scripts/test_new_objects.py save theirs by themselves.
Run from any folder:
python scripts/make_results.py [--text-only]
"""

import argparse
import sys

from record_dataset import REPOSITORY
from rivet.policy.results import ResultsPage

PAGE = REPOSITORY / "docs" / "results.md"
TEMPLATE = REPOSITORY / "docs" / "results.template.md"
IMAGES = REPOSITORY / "docs" / "images"


def main():
    parser = argparse.ArgumentParser(description="Write the results page")
    parser.add_argument("--text-only", action="store_true", help="leave the pictures as they are")
    args = parser.parse_args()
    page = ResultsPage(REPOSITORY)
    PAGE.write_text(page.write(TEMPLATE.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    print(f"wrote {PAGE}")
    if not args.text_only:
        page.success_chart().savefig(IMAGES / "success.png", dpi=130)
        for name, recording in page.examples().items():
            page.strip(recording).save(IMAGES / f"{name}.jpg", quality=88)
            print(f"{name}: {recording.relative_to(REPOSITORY)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
