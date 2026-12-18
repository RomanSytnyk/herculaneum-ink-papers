"""Recalculate the statistical results of Spatial using only Python's standard library."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'input'
FIELDS = {'K': 5, 'W': 8, 'A': 2}
REGIONS = [f'{f}{j}' for f in 'AKW' for j in range(FIELDS[f])]
SCORES = ('complete', 'tile', 'neutral', 'corrected')


def require(test, message):
    if not test:
        raise ValueError(message)


def load(name, keys, n):
    with (DATA / (name + '.csv')).open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    out = {tuple(r[k] for k in keys.split()): r for r in rows}
    require(len(out) == len(rows) == n, f'{name}: missing, extra or duplicate rows')
    return out


def auc(row, name='wins'):
    n = 2 * int(row['ink']) * int(row['background'])
    w = int(row[name+'2'])
    require(n > 0 and 0 <= w <= n, f'Invalid rank counts in {row}')
    return w / n


def rates(row):
    pos = int(row['tp']) / int(row['ink'])
    neg = int(row['fp']) / int(row['background'])
    require(0 <= pos <= 1 and 0 <= neg <= 1, 'Invalid threshold counts')
    return pos, neg


def spread(x):
    return min(x), max(x)


def omitted(x):
    return spread([mean(x[:i]+x[i+1:]) for i in range(len(x))])


def field(f):
    return [k for k in REGIONS if k.startswith(f)]


def score_jump(rows):
    n = sum(int(r['n']) for r in rows)
    require(n > 0, 'No valid crossings')
    mids = [sum(float(r[name+'_mid']) for r in rows)/n for name in ('tile','wide')]
    sides = [sum(float(r[name+'_flanks']) for r in rows)/(8*n) for name in ('tile','wide')]
    excess = (mids[0]-sides[0]) - (mids[1]-sides[1])
    return mids[0], sides[0], mids[1], sides[1], excess


def split_pairs(record, area):
    # Within either rectangular layout, both layouts, or neither.
    full = (int(area['ink'])*int(area['background']), int(area['tile2']), int(area['corrected2']))
    h, v, both = [tuple(int(record[key+s]) for s in ('','_tile2','_wide2'))
                  for key in ('h','v','both')]
    one = tuple(a+b-2*c for a,b,c in zip(h,v,both))
    neither = tuple(t-a-b for t,a,b in zip(full,one,both))
    total = full[0]
    for label,(n,x,y) in zip(('both','one','neither'),(both,one,neither)):
        require(0 <= min(x,y) and max(x,y) <= 2*n, 'Invalid partition of pairs')
        yield label,n,n/total,(y-x)/(2*total),(y-x)/(2*n) if n else 'NA'


def calculate():
    regions = load('regions','id mask',46)
    bands = load('bands','id mask band',120)
    pairs = load('pairs','id mask band',60)
    seams = load('seams','id mask support lines',180)
    stats = load('statistics','id',15)
    trials = load('draws','id draw',75)
    tests = load('diagnostics','field mode',11)
    shapes = load('shape','field index',4)
    links = load('overlap','field rounding',4)
    optical = load('registration','field index',4)
    output = {}

    def add(name, header):
        output[name+'.csv'] = [header.split()]
        return output[name+'.csv'].append

    regional = add('regions', 'region mask complete tile neutral corrected window_gain encoder_gain tpr fpr')
    scores = {}
    for key,r in regions.items():
        vals = tuple(auc(r, label) for label in SCORES)
        full,tile,neutral,wide = vals
        scores[key] = vals
        regional((*key,*vals,wide-tile,wide-neutral,*rates(r)))

    table2 = add('table2','field mask complete tile neutral corrected')
    for mask in 'DP':
        for f in FIELDS:
            row = [scores[k,mask] for k in field(f)]
            table2((f,mask,*map(mean,zip(*row))))
    count = lambda rows: sum(x>0 for x in rows)
    group = [scores[k,'D'] for k in field('K')]
    dif = [w-t for _,t,_,w in group]
    adjust = [w-n for _,_,n,w in group]
    loss = mean(a-w for a,_,_,w in group)
    primary = add('decisions','comparison n_regions mean_gain improved median_gain omit_low omit_high loss_vs_complete mean_target pass')
    window_ok = mean(dif)>=0.050 and count(dif)>=4 and loss<=0.050
    encoder_ok = mean(adjust)>=0.020 and count(adjust)>=4
    primary(('window',len(dif),mean(dif),count(dif),median(dif),*omitted(dif),loss,.050,window_ok))
    primary(('encoder',len(adjust),mean(adjust),count(adjust),median(adjust),*omitted(adjust),'NA',.020,encoder_ok))
    require(window_ok and not encoder_ok, 'Decision changed')
    ink,bg = [sum(int(regions[k,'D'][tag]) for k in field('K')) for tag in ('ink','background')]
    all_sites = 192**2 * len(group)
    hidden = 3 * (192//32)**2 * len(group)
    add('support','total missing ink background unlabelled')((all_sites,hidden,ink,bg,all_sites-hidden-ink-bg))

    shared = add('statistics','field encoder wide local_tiles shared_tiles gain_with_shared improved')
    for f in FIELDS:
        for i,name in ((3,'corrected'),(2,'neutral')):
            rows = []
            for k in field(f):
                r = dict(regions[k,'D'],**stats[k,])
                local = scores[k,'D'][1] if i==3 else auc(r,'neutral_local')
                wide = scores[k,'D'][i]
                fixed = auc(r,name+'_shared')
                rows.append((wide,local,fixed,wide-fixed))
            shared((f,name,*map(mean,zip(*rows)),count([r[-1] for r in rows])))

    rank_rows = add('pairs','region mask band tiles_shared pairs proportion contribution conditional_gain')
    by_distance = add('bands','region mask band tile corrected gain')
    for key,r in bands.items():
        small,wide = auc(r,'tile'),auc(r,'corrected')
        by_distance((*key,small,wide,wide-small))
    delta_rows = add('boundaries','region mask support tile_mid tile_flanks wide_mid wide_flanks excess shifted both one')
    table3 = add('table3','field excess shifted near intermediate interior improved_interior omit_low omit_high')
    tile_summary = add('composition','field neither_weight neither_contribution overall_gain')
    for f in FIELDS:
        base, gain, weights = [],[],[]
        for k in field(f):
            for mask in 'DP':
                for support in ('native','intersection'):
                    at = lambda q: seams[k,mask,support,q]
                    jump = score_jump([at('both'),at('one')])
                    shift,both,one = [score_jump([at(tag)])[-1] for tag in ('shifted','both','one')]
                    delta_rows((k,mask,support,*jump,shift,both,one))
                    require(jump[-1]>shift and both>one, f'Boundary pattern changed in {k} {mask} {support}')
                    if mask=='D' and support=='native':
                        base.append((jump[-1],shift))
                for band in ('all','8-15'):
                    area = bands[k,mask,band]
                    if band=='all':
                        require(all(area[t]==regions[k,mask][t] for t in ('ink','background','tile2','corrected2')),
                                'Inconsistent regional totals')
                    rows = list(split_pairs(pairs[k,mask,band],area))
                    total = auc(area,'corrected')-auc(area,'tile')
                    require(abs(sum(r[3] for r in rows)-total)<1e-12, 'Rank contributions do not add')
                    for row in rows:
                        rank_rows((k,mask,band,*row))
                    if mask=='D' and band=='all':
                        weights.append((rows[2][2],rows[2][3],total))
            a = [bands[k,'D',band] for band in ('0-3','4-7','8-15')]
            gain.append([auc(r,'corrected')-auc(r,'tile') for r in a])
        interior = [r[2] for r in gain]
        table3((f,*map(mean,zip(*base)),*map(mean,zip(*gain)),count(interior),*omitted(interior)))
        tile_summary((f,*map(mean,zip(*weights))))

    initial = add('first_draw','mask ink background mean_encoder_gain')
    for mask in ('P*','E*'):
        subset = [regions[k,mask] for k in field('W')]
        initial((mask,*(sum(int(r[q]) for r in subset) for q in ('ink','background')),
                  mean(auc(r,'corrected')-auc(r,'neutral') for r in subset)))

    table4 = add('table4','field square scattered contrast draw_min draw_max omit_min omit_max regions_changing_sign stable')
    repeats = add('repeats','region square scattered contrast minimum maximum changed_sign')
    for f in FIELDS:
        effects, gaps = [],[]
        flips = 0
        for k in field(f):
            row = []
            for j in range(1,6):
                r = trials[k,str(j)]
                require(int(r['square_seed'])==310000+100*j+REGIONS.index(k), 'Unexpected seed')
                p,e = [auc(r,m+'_corrected')-auc(r,m+'_neutral') for m in ('square','scattered')]
                effects.append((p,e))
                row.append(p-e)
            flip = min(row)<0<max(row)
            flips += int(flip)
            gaps.append(row)
            repeats((k,*map(mean,zip(*effects[-5:])),mean(row),*spread(row),flip))
        estimates = list(map(mean,gaps))
        lo,hi = spread(list(map(mean,zip(*gaps))))
        a,b = omitted(estimates)
        stable = min(lo,a)>0 or max(hi,b)<0
        table4((f,*map(mean,zip(*effects)),mean(estimates),lo,hi,a,b,flips,stable))

    diagnostics = add('diagnostics','field mode available ink background auc tpr fpr')
    for key,r in tests.items():
        diagnostics((*key,r['available'],r['ink'],r['background'],auc(r),*rates(r)))
    whole = int(tests['full_A','main']['available'])
    old = int(tests['full_A','R']['available'])
    add('coverage','sites observed previous added')((896*1536,whole,old,whole-old))
    shape = add('shape','field test index hits observed fraction within_limit')
    for (tag,idx),r in shapes.items():
        value = int(r['hit'])/int(r['available'])
        shape((tag,r['test'],idx,r['hit'],r['available'],value,
               value<=.20 if tag=='full_A' else 'NA'))
    registration = add('registration','field index dice distance_um touches_edge clears_dice_and_edge')
    for (tag,idx),r in optical.items():
        common = int(r['common'])
        a,b = int(r['contour']),int(r['relief'])
        require(0<=common<=min(a,b),'Invalid mask intersection')
        dice = 2*common/(a+b)
        registration((tag,idx,dice,float(r['distance_um']),r['touches_edge'],dice>=.85 and r['touches_edge']=='False'))
    overlap = add('overlap','rounding total centres_inside')
    for rounding in ['up','down']:
        overlap((rounding,*(sum(int(links[f,rounding][q]) for f in ('K','W')) for q in ('total','inside'))))

    print(f'K: corrected window minus tiles {mean(dif):+.6f}, {count(dif)}/5 positive, primary rule met.')
    print(f'K: correction minus neutral {mean(adjust):+.6f}, {count(adjust)}/5 positive, mean below 0.020.')
    print(f'Primary support: {ink} ink and {bg} background sites.')
    print('All 15 sparse-mask regions had larger excesses at actual boundaries than at shifted lines.')
    print('All 60 partitions of ink-background pairs agree with the corresponding AUC differences.')
    return output


def encode(rows):
    text = StringIO()
    w = csv.writer(text,lineterminator='\n')
    for row in rows:
        require(len(row)==len(rows[0]), 'Output row length changed')
        w.writerow([f'{x:.10f}' if isinstance(x,float) else str(x) for x in row])
    return text.getvalue().encode('utf-8')



def check_paper(file, outputs):
    """Match values in the three results tables, allowing for printed precision."""
    text = file.read_text(encoding='utf-8')
    def table(num):
        first = text.split('\nTable '+str(num)+'. ',1)[1]
        rows = []
        for line in first.splitlines():
            if line.startswith('|'):
                rows.append([x.strip() for x in line.strip('|').split('|')])
            elif rows:
                break
        return rows[2:]
    def check_cells(actual, target):
        require(len(actual)==len(target),'Wrong number of cells')
        for val,display in zip(actual,target):
            number = display.replace('−','-').replace('≈','')
            n = len(number.split('.')[-1])
            require(float(f'{val:.{n}f}')==float(number),f'Manuscript mismatch {val} vs {display}')
    for num in (2,3,4):
        rows = outputs[f'table{num}.csv'][1:]
        hit = set()
        for f,*cols in table(num):
            f = {'w058':'K','w060':'W','PHerc. 841':'A'}.get(f,f)
            if num==2:
                mask = {'Sparse':'D','Square':'P'}[cols[0]]
                source, = [r[2:] for r in rows if r[:2]==(f,mask)]
                check_cells(source,cols[1:])
                hit.add((f,mask))
            elif num==3:
                source, = [r[1:6] for r in rows if r[0]==f]
                check_cells(source,cols)
                hit.add(f)
            else:
                source, = [r[1:8] for r in rows if r[0]==f]
                check_cells(source,[*cols[:3],*cols[3].split(' to '),*cols[4].split(' to ')])
                hit.add(f)
        require(len(hit)==len(rows),f'Missing rows in Table {num}')
    print('All numerical cells of Tables 2 to 4 agree with the manuscript.')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path, help='Write recalculated CSVs to a new or empty directory.')
    parser.add_argument('--paper',type=Path, help='Also compare Tables 2 to 4 with the Markdown paper.')
    args = parser.parse_args()
    if args.out:
        require(not args.out.exists() or (args.out.is_dir() and not any(args.out.iterdir())),
                'The output directory must be new or empty.')
    for line in (ROOT/'inputs.sha256').read_text(encoding='ascii').splitlines():
        expected,name = line.split('  ')
        require(Path(name).name==name, 'Unexpected filename')
        require(sha256((DATA/name).read_bytes()).hexdigest()==expected,'Input changed: '+name)
    values = calculate()
    if args.paper:
        check_paper(args.paper,values)
    outputs = {k:encode(v) for k,v in values.items()}
    reference = ROOT/'expected'
    require(set(outputs)=={p.name for p in reference.glob('*.csv')},'Unexpected set of reference files')
    for name,value in outputs.items():
        expected = (reference/name).read_bytes().replace(b'\r\n',b'\n')
        require(expected==value, 'Numerical check failed: '+name)
    if args.out:
        args.out.mkdir(exist_ok=True,parents=True)
        for name,value in outputs.items():
            with (args.out/name).open('xb') as f:
                f.write(value)
    print(f'PASS. {len(outputs)} recalculated CSV files match the reference tables.')


if __name__=='__main__':
    main()

