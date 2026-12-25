import cv2 as cv,numpy as np,sys,scene28,threading,shop36,ink32,awning36
p=scene28.EXAMPLES[1]
for mode in sys.argv[1:]:
 raw=cv.imread('../studio36/raw'+mode+'.png')[:,:,::-1]
 spec=scene28.parse_prompt(p)[1]
 if mode=='pure':
    a,loc=shop36.street(raw,42,3,'정사각형',threading.Event(),lambda *a:None)
    pic,records,bg=ink32.fit_layers(a,spec,loc)
 else:
    pic,note,bg,records=awning36.compose(raw,spec,threading.Event(),print)
 print(mode,[(r['layout']['font'],r['layout']['ink_bounds'],r['layout']['tracking']) for r in records])
 print(np.round([e['quad'] for e in records],1))
 cv.imwrite(mode+'.png',pic[:,:,::-1])
 cv.imwrite('sm'+mode+'.png',cv.resize(pic[:,:,::-1],(696,696),interpolation=cv.INTER_AREA))
