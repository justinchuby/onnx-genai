"""Independent Fraction CTTS->raw-PCM positions; no candidate reader/decoder."""
from fractions import Fraction as F
from pathlib import Path
import json

def case(runs, horizon, scale=48000, frames=None, rate=F(1)):
    durations=[960*scale//48000]*12+[120*scale//48000]
    offsets=[offset for count,offset in runs for _ in range(count)]
    assert len(offsets)==len(durations)
    spans=[];decode=0
    for duration,offset in zip(durations,offsets):
        begin=F((decode+offset)*48000,scale);end=F((decode+duration+offset)*48000,scale)
        # Merge continuous equal-offset packets to preserve interpolation.
        if spans and spans[-1][1]==begin and spans[-1][3]==F(decode*48000,scale):
            old=spans[-1];spans[-1]=(old[0],end,old[2],F((decode+duration)*48000,scale))
        else:spans.append((begin,end,F(decode*48000,scale),F((decode+duration)*48000,scale)))
        decode+=duration
    assert max(s[1] for s in spans)==F(horizon*48000,scale)
    positions=[]
    for frame in range(frames if frames is not None else -(-horizon*48000//scale)):
        t=frame*rate;found=[s for s in spans if s[0]<=t<s[1]];assert len(found)<=1
        if not found:positions.append(None);continue
        begin,end,raw,rawend=found[0];point=raw+t-begin
        positions.append([point.numerator,point.denominator,-(-rawend.numerator//rawend.denominator)-1])
    return {'runs':runs,'composition_end_ticks':horizon,'declared_duration_ticks':sum(durations),'scale':scale,'positions':positions}
cases={
 'positive_gap':case([(13,120)],11760),
 'negative_clip':case([(13,-120)],11520),
 'positive_default':case([(13,120)],11760,frames=11640),
 'negative_default':case([(13,-120)],11520,frames=11640),
 'reordered':case([(1,960),(1,-960),(11,0)],11640),
 'fractional_gap':case([(13,1)],23281,96000),
 'fractional_reordered_boundary':case([(1,1921),(1,-1919),(11,1)],23281,96000),
 'fractional_gap_boundary':case([(1,0),(12,1)],11641,frames=2048,rate=F(1,2)),
 'reordered_rate':case([(1,960),(1,-960),(11,0)],11640,frames=1280,rate=F(3,2)),
}
p=Path(__file__).with_name('composition-oracles.json');p.write_text(json.dumps({'authority':'Independent Python Fraction compressed-run specification over direct libopus raw reference; not candidate output.','cases':cases},separators=(',',':'))+'\n')
