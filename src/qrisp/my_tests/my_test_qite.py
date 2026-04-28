import sys
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from tests.algorithms_tests.test_QITE_heisenberg import test_qite_heisenberg

if __name__ == "__main__":
    test_qite_heisenberg()
    print("Test completed successfully!")