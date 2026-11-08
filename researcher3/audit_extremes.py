"""Check selected extreme records directly against committed raw ZIP contents."""
from pathlib import Path
import argparse, zipfile
import pandas as pd

def main():
    p=argparse.ArgumentParser(); p.add_argument('--repo',type=Path,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    examples=pd.read_csv(a.output/'extreme_examples.csv',dtype={'primaryid':str})
    ids=set(examples.primaryid); records=[]
    for archive in sorted((a.repo/'06_FDA_AEMS_Main').glob('*.zip')):
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                table=Path(name).name[:4]
                if not name.endswith('.txt') or table not in ['DEMO','DRUG','REAC']: continue
                cols={'DEMO':['primaryid','age','age_cod'],'DRUG':['primaryid','drug_seq','drugname','role_cod'],'REAC':['primaryid','pt']}[table]
                pieces=[]
                with z.open(name) as f:
                    for d in pd.read_csv(f,sep='$',dtype='string',usecols=cols,encoding='latin1',keep_default_na=False,chunksize=250000):
                        pieces.append(d[d.primaryid.isin(ids)])
                d=pd.concat(pieces)
                for pid,g in d.groupby('primaryid'):
                    row={'archive':archive.name,'table':table,'primaryid':pid,'raw_rows':len(g)}
                    if table=='DEMO': row.update(age=g.age.iloc[0],age_cod=g.age_cod.iloc[0])
                    if table=='DRUG': row.update(distinct_sequences=g.drug_seq.nunique(),distinct_raw_names=g.drugname.nunique(),example_names=' | '.join(g.drugname.drop_duplicates().head(6)))
                    if table=='REAC': row.update(distinct_terms=g.pt.nunique(),example_terms=' | '.join(g.pt.drop_duplicates().head(6)))
                    records.append(row)
    pd.DataFrame(records).to_csv(a.output/'raw_extreme_audit.csv',index=False)

if __name__=='__main__': main()
