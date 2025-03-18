import ast
import sys
from pathlib import Path

def get_module_name(file_path, root_dir):
    """Generate module name from file path relative to root directory"""
    relative_path = file_path.relative_to(root_dir)
    return relative_path.with_suffix('').as_posix().replace('/', '.')

def find_unimported_files(root_dir):
    root_dir = Path(root_dir)
    py_files = list(root_dir.glob('**/*.py'))
    module_map = {get_module_name(f, root_dir): f for f in py_files}

    imported_modules = set()

    for file_path in py_files:
        try:
            tree = ast.parse(file_path.read_text(), filename=str(file_path))
        except (SyntaxError, UnicodeDecodeError):
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_modules.add(alias.name.split('.')[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module == '__future__':
                    continue

                importer_module = get_module_name(file_path, root_dir)
                if node.level > 0:  # Handle relative imports
                    parts = importer_module.split('.')
                    if node.level > len(parts):
                        continue
                    base = '.'.join(parts[:len(parts)-node.level+1])
                    absolute_module = f"{base}.{node.module}" if node.module else base
                else:
                    absolute_module = node.module

                if absolute_module:
                    imported_modules.add(absolute_module.split('.')[0])

    return [f for mod, f in module_map.items() 
            if mod.split('.')[0] not in imported_modules and f.name != '__init__.py']

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python find_unimported.py <directory>")
        sys.exit(1)
    
    unimported = find_unimported_files(Path(sys.argv[1]))
    print("Unimported Python files:")
    for path in unimported:
        print(f"• {path.relative_to(sys.argv[1])}")
