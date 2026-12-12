import csv, collections, sys
rows=list(csv.reader(open("scan_open.csv")))
for x0,x1,y0,y1 in ((0.63,0.75,-0.38,-0.20),(0.60,0.75,-0.59,-0.29),(0.60,0.72,-0.26,-0.08)):
    print("xy box", x0,x1,y0,y1)
    sub=[r for r in rows if x0-1e-6<=float(r[0])<=x1+1e-6 and y0-1e-6<=float(r[1])<=y1+1e-6]
    for d in sorted({float(r[2]) for r in sub}):
        c=collections.Counter(r[6] or "OK" for r in sub if float(r[2])==d)
        n=sum(c.values())
        print("  d %+6.1f ok %.2f %s" % (d, c["OK"]/n, dict(c.most_common(4))))
