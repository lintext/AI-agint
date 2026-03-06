import importlib.util
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
APP_CORE = os.path.join(ROOT, 'app_core.py')
spec = importlib.util.spec_from_file_location('app_core', APP_CORE)
app_core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app_core)
if __name__ == '__main__':
    app_core.run_all_tests()
