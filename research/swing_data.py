import io, os, pathlib, requests, zipfile
out=pathlib.Path("research_output"); out.mkdir(exist_ok=True)
url="https://api.github.com/repos/"+os.environ["REPOSITORY"]+"/actions/artifacts/"+os.environ["ARTIFACT_ID"]+"/zip"
r=requests.get(url,headers={"Authorization":"Bearer "+os.environ["GH_TOKEN"],"Accept":"application/vnd.github+json"},timeout=120)
r.raise_for_status()
with zipfile.ZipFile(io.BytesIO(r.content)) as z:
 for n in z.namelist():
  if n.endswith("_daily_history.csv"):
   (out/pathlib.Path(n).name).write_bytes(z.read(n))
if not list(out.glob("*_daily_history.csv")): raise RuntimeError("No historical candles found")
