from pathlib import Path
a=Analysis(['studio28.py'],pathex=['../intent13/lib'],binaries=[('../intent13/lib/onnxruntime/capi/onnxruntime_providers_shared.dll','onnxruntime/capi')],datas=[('../studio15/weights/encoder.onnx','weights'),('../studio15/weights/decoder.onnx','weights'),('logo.gif','.'),('spectrum25.dll','.'),('files.json','.'),('fit26','fit26')],hiddenimports=[],excludes=['scipy','matplotlib','torch','transformers','sklearn','onnx','PyQt5','IPython','tensorflow','pandas','pytest','pyarrow','create19','numba','sympy','setuptools','win32com'])
pyz=PYZ(a.pure)
exe=EXE(pyz,a.scripts,exclude_binaries=True,contents_directory='_PS28',name='PhotoSeed_37',debug=False,strip=False,upx=False,console=False)
coll=COLLECT(exe,a.binaries,a.datas,strip=False,upx=False,name='PhotoSeed_37')
