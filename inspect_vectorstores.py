import pkgutil
import importlib
pkgs = ['langchain','langchain_core','langchain.vectorstores','langchain_core.vectorstores']
for p in pkgs:
    try:
        mod = importlib.import_module(p)
        print(p, 'OK', getattr(mod, '__file__', getattr(mod, '__path__', 'builtin')))
    except Exception as e:
        print(p, 'ERR', type(e).__name__, str(e))

# list submodules for langchain_core if present
try:
    import langchain_core
    print('langchain_core path:', langchain_core.__file__)
    print('modules:', [m.name for m in pkgutil.iter_modules(langchain_core.__path__)])
except Exception as e:
    print('langchain_core ERR', type(e).__name__, str(e))

# try to import FAISS directly
for name in ['langchain.vectorstores.FAISS','langchain_core.vectorstores.FAISS','langchain.vectorstores','langchain_core.vectorstores']:
    try:
        module_name = name.rsplit('.',1)[0] if '.' in name else name
        mod = importlib.import_module(module_name)
        print('Imported', module_name, 'has attrs:', [a for a in dir(mod) if 'FAISS' in a or 'faiss' in a.lower()][:20])
    except Exception as e:
        print('Import fail', name, type(e).__name__)
