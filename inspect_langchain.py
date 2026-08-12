import pkgutil
import importlib
import langchain
print('langchain file:', langchain.__file__)
mods = [m.name for m in pkgutil.iter_modules(langchain.__path__)]
print('modules:', mods)
# try to import text_splitter alternatives
for name in ['langchain.text_splitter','langchain_core.text_splitter','langchain_core.text_splitter','langchain.text_splitter_recursive','langchain_core.text_splitter']:
    try:
        mod = importlib.import_module(name)
        print(name, 'OK')
    except Exception as e:
        print(name, 'ERR', e.__class__.__name__)
