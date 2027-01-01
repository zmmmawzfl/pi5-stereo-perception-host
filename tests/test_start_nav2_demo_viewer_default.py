"""Nav2 web viewer is opt-in: WITH_VIEWER=0 by default after 2027-01-01."""
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "start_nav2_demo.sh"

class Nav2ViewerDefaultTest(unittest.TestCase):
    def test_shell_script_parses(self):
        cp = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
        self.assertEqual(cp.returncode, 0, cp.stderr)

    def test_viewer_defaults_off_and_is_validated(self):
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertIn('WITH_VIEWER="${WITH_VIEWER:-0}"', text)
        self.assertIn("for flag in WITH_SEMANTIC WITH_IMU WITH_VIEWER SEMANTIC_MAP_TO_ODOM; do", text)
        self.assertIn('if [ "$WITH_VIEWER" = 1 ]; then\n  start_proc nav2_viewer', text)

    def test_readiness_does_not_require_viewer_unless_opt_in(self):
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertIn('if lsof -nP -iTCP:"$PREVIEW_PORT" -sTCP:LISTEN >/dev/null 2>&1; then', text)
        self.assertIn('if [ "$WITH_VIEWER" != 1 ] || lsof -nP -iTCP:"$VIEWER_PORT" -sTCP:LISTEN >/dev/null 2>&1; then break; fi', text)
        self.assertIn('echo "Nav2 viewer : off (默认关；WITH_VIEWER=1 可开启)"', text)

    def test_opencv_omp_default_profile(self):
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertIn('OPENCV_THREADS="${OPENCV_THREADS:-4}"', text)
        self.assertIn('OPENCV_OMP_SITE="${OPENCV_OMP_SITE:-$ROOT/../releases/opencv_omp_5.1.0_20270101/lib/python3.11/site-packages}"', text)
        self.assertIn('--opencv-threads "$OPENCV_THREADS"', text)
        self.assertIn('export PYTHONPATH="$OPENCV_OMP_SITE:$PYTHONPATH"', text)
        self.assertIn('if [ -z "${PYTHON:-}" ] && [ -x "$ROOT/.venv/bin/python" ]; then', text)

    def test_docs_tell_users_viewer_is_opt_in(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        ros2 = (ROOT / "docs" / "ROS2.md").read_text(encoding="utf-8")
        self.assertIn("Nav2 网页 viewer", readme)
        self.assertIn("WITH_VIEWER=1", readme)
        self.assertIn("WITH_VIEWER=1", ros2)
        self.assertLess(readme.index("WITH_VIEWER=1"), readme.index("Nav2 viewer（仅 `WITH_VIEWER=1`）") + 1)

if __name__ == "__main__":
    unittest.main()
