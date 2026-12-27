"""Task 4: 4-, 8- and m-connectivity. Images are SYNTHETIC."""
import cv2, numpy as np, time
rng = np.random.default_rng(2)
N4 = [(-1,0),(1,0),(0,-1),(0,1)]; ND = [(-1,-1),(-1,1),(1,-1),(1,1)]

def m_label(b):
    """Flood fill using m-adjacency."""
    p = np.pad(b>0,1); lab = np.zeros(p.shape,np.int32); n=0
    for s in zip(*np.nonzero(p)):
        if lab[s]: continue
        n+=1; lab[s]=n; st=[s]
        while st:
            r,c = st.pop()
            nb = [(r+i,c+j) for i,j in N4]
            # diagonal link only if there is no shared 4-neighbour
            nb += [(r+i,c+j) for i,j in ND if not (p[r+i,c] or p[r,c+j])]
            for q in nb:
                if p[q] and not lab[q]: lab[q]=n; st.append(q)
    return n, lab[1:-1,1:-1]

def count(b, mode, min_area=1):
    if mode=="m":
        n,l = m_label(b); areas = np.bincount(l.ravel())[1:]
    else:
        n,l,s,_ = cv2.connectedComponentsWithStats(b,connectivity=mode); areas=s[1:,4]
    return int((areas>=min_area).sum())

def pat(rows): return np.uint8([[255*int(c) for c in r] for r in rows])
patterns = {   # name: (image, manually counted objects, treating diagonal contact as joined)
 "diagonal line": (pat(["1000","0100","0010","0001"]),1),
 "checkerboard 3x3": (pat(["101","010","101"]),1),
 "double path": (pat(["011","010","001"]),1),
 "two separate blocks": (pat(["11011","11011"]),2),
 "blocks touching at corner": (pat(["1100","1100","0011","0011"]),2)}
print("Synthetic patterns: name, expected, C4, C8, Cm")
for k,(b,e) in patterns.items(): print(f"{k:27s} {e}  {count(b,4)}  {count(b,8)}  {count(b,'m')}")

S = 1600/120            # px per mm (2 MP camera over 120 mm)
def strip(case):
    img = np.full((int(60*S),int(90*S)),60,np.uint8)
    cen = [[int((13+16*(i%5))*S), int((18+24*(i//5))*S)] for i in range(10)]
    r = int(4*S); expected = 10
    if case==3: cen[1][0] = cen[0][0]+2*r-1        # touching: truth still 10
    for i,c in enumerate(cen):
        if case==1 and i==4: expected=9; continue    # missing
        cv2.circle(img,tuple(c),r,200,-1)
    if case==4: cv2.line(img,(cen[2][0]-r,cen[2][1]),(cen[2][0]+r,cen[2][1]),60,4)  # broken in two
    if case==4: expected=11                         # pieces present
    if case==5: cv2.circle(img,(cen[2][0]+r//2,cen[2][1]),r,60,-1)        # crescent
    if case>=6:
        for _ in range((case-5)*30):
            img[rng.integers(img.shape[0]),rng.integers(img.shape[1])] = 200  # noise
    img = np.clip(img+rng.normal(0,5,img.shape),0,255).astype(np.uint8)
    return img, cv2.threshold(img,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1], expected

print("\nStrips: case, expected pieces, C4, C8, Cm, C8 with area>=100 px, ms(4), ms(8), ms(m)")
for k in range(10):
    g,b,e = strip(k); res=[]; ts=[]
    for mode in (4,8,"m"):
        t=time.perf_counter(); res.append(count(b,mode)); ts.append(1000*(time.perf_counter()-t))
    print(k,e,*res,count(b,8,100),*[f"{t:.1f}" for t in ts])
    _,l = cv2.connectedComponents(b,connectivity=8)
    out = np.uint8((l*37)%180); col = cv2.cvtColor(cv2.merge([out,np.uint8((l>0)*255),np.uint8((l>0)*255)]),cv2.COLOR_HSV2BGR)
    cv2.imwrite(f"labelled_{k}.png",col)

g,b,_ = strip(0)
cs,_ = cv2.findContours(b,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
cs = sorted(cs,key=lambda c:(cv2.boundingRect(c)[1]//100,cv2.boundingRect(c)[0]))
x,y,w,h = cv2.boundingRect(cs[0]); x2 = cv2.boundingRect(cs[1])[0]
print(f"\nCalibration: {1/S:.3f} mm/px; 0.4 mm = {0.4*S:.1f} px")
def dist(p,q):
    d=np.abs(np.subtract(p,q)); return {"De":np.hypot(*d),"D4":d.sum(),"D8":d.max()}
cy=y+h//2
pts = {"horizontal diameter (true 8 mm)":((x,cy),(x+w-1,cy)),
       "horizontal gap (true 8 mm)":((x+w-1,cy),(x2,cy)),
       "45-degree diameter (true 8 mm)":tuple((x+w/2+s*4*S/2**.5, cy+s*4*S/2**.5) for s in (-1,1))}
for k,(p,q) in pts.items(): print(k, {n:round(float(v/S),2) for n,v in dist(p,q).items()},"mm")
