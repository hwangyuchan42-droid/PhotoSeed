from pathlib import Path
def rep(f,*pairs):
 p=Path(f)
 s=p.read_text('utf8')
 for a,b in pairs:
    assert a in s,a
    s=s.replace(a,b)
 p.write_text(s,encoding='utf8')
rep('ink32.py',("        if kind in ('사진 간판','점포 간판'):\n            import sign35","        if spec['sign'] and kind!='인쇄면':\n            import letterfit37"),('            sign35.decorate(src,poly,local,kind_profile,used)',"            inner=letterfit37.prepare(src,poly,local,kind_profile,opts,used,kind)"),("            if kind=='점포 간판':inner=poly.mean(0)+.805*(poly-poly.mean(0))\n",""),("        layout={}\n        pic,note","        layout=dict(print_area=inner.tolist(),tracking=kind_profile.get('tracking',0))\n        pic,note"))
rep('letters24.py',("    note=('간판 원근'", """    if metrics is not None:metrics.update(font=', '.join(families),ink_bounds=list(cv.boundingRect(a)))
    note=('간판 원근'"""))
rep('awning36.py',("    ranked=[]","    import letterfit37\n    ranked=[];fallback=[]"),("            q=p.mean(0)+(p-p.mean(0))*1.12","            q=p.mean(0)+(p-p.mean(0))*1.12\n            fallback.append(id(q))"),("    return [(p,'점포 간판')", """    if any(id(p) in fallback for p in selected):
        lines=letterfit37.border_lines(img)
        for j,p in enumerate(selected):
            if id(p) in fallback:
                selected[j]=letterfit37.extend_face(p,lines,img.shape,selected[:j]+selected[j+1:])
    return [(p,'점포 간판')"""))
rep('studio28.py',('PhotoSeed 36','PhotoSeed 37'),('PhotoSeed36_', 'PhotoSeed37_'),('36    /','37    /'),('check36-','check37-'))
rep('PhotoSeed_28.spec',('PhotoSeed_36','PhotoSeed_37'))
rep('package37.py',('PhotoSeed_36','PhotoSeed_37'),('dist36','dist37'),('Guide36','Guide37'),("files.extend([","files.extend(['letterfit37.py','test37.py',"))
rep('BUILD.txt',('studio36','studio37'),('PhotoSeed_36','PhotoSeed_37'),('test35 test36','test35 test36 test37'))
rep('Guide37.txt',('PhotoSeed 36   |','PhotoSeed 37   |'),('PhotoSeed_36.exe','PhotoSeed_37.exe'),('35에서 진행 중인 작업은 36으로','36에서 진행 중인 작업은 37으로'))
