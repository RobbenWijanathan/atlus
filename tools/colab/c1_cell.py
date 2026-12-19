"""Combined with the existing Colab transport prelude by c1_stage."""
def campaign():
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    report(phase="loading")
    archive=base/"data.zip"
    with archive.open("wb") as dest:
        for name in parts:
            with (root/name).open("rb") as source:
                shutil.copyfileobj(source,dest)
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=EXPECTED:
        raise ValueError("Invalid package")
    with zipfile.ZipFile(archive) as z:
        z.extractall(base)
    for rel,digest in restore.items():
        path=root/rel.replace("/","_")
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError("Invalid checkpoint")
        (out/rel).parent.mkdir(exist_ok=True)
        shutil.copyfile(path,out/rel)
    sys.path.insert(0,str(base))
    from c1.c1_train import Dataset,fit,torch
    import json
    settings=json.loads((base/"panel"/"panel.json").read_bytes())
    if "source_weights" in settings:
        from c1.c1_balance import Dataset
    if "protocol" in settings:
        from c1.c1_protocol import Dataset,fit
    elif "anchor" in settings:
        from c1.c1_anchor import Dataset,fit
    report(task=TASK,device=torch.cuda.get_device_name(),version=str(torch.__version__),
           restored=list(restore),archive=EXPECTED)
    panel=Dataset(base/"panel")
    def update(path,state):
        publish(path)
        report(phase="training",epoch=state["epoch"],selected=state["selected"],
               best=state["best"],latest=state["curve"][-1])
    fit(panel,TASK[0],int(TASK.split("-")[1]),out/TASK,publish=update,limit=2 if CHECK else 100,check=CHECK)
    status["finished"].append(TASK)
    report(phase="complete")


try:
    campaign()
except BaseException:
    report(phase="failed",error=traceback.format_exc()[-1800:])
    raise
