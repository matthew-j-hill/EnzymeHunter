#!/usr/bin/env python3
"""
EnzymeHunter for large protein sets (a whole proteome per run, or chunks of one).

Same method as EnzymeHunter.py (ESM-2 contact-map mode); what changes is how it
runs:

  - every run works in its own fresh --workdir (best on node-local disk): no
    fixed paths inside the repository, so no files from earlier runs can be
    picked up; models and reference data are read from --assets
  - the GPU the job was given is used (EnzymeHunter.py forces
    CUDA_VISIBLE_DEVICES=1)
  - contact maps go straight from ESM-2 650M into ResNet-101 in memory; no
    L x L matrices are written to disk
  - contact maps use at most --max-len residues (default 1022, the same cap the
    ESM-2 3B embedding step already applies); EnzymeHunter.py used full length
  - ESM extraction, DIAMOND and TM-Vec are checked: a failing step stops the run
  - EC assignment (maximum separation against the split100 EC centres) runs in
    blocks of --ec-block proteins; each protein's call is independent of the
    others, so the result is the same as one pass, without building a
    proteins x ECs Python dictionary that cannot fit in memory for a proteome
  - the TM-Vec merge keeps proteins without a TM-Vec hit (they keep their
    maximum-separation EC) instead of dropping them
  - the first DIAMOND hit is kept (EnzymeHunter.py reads it as a header line
    and loses it)
  - PyTorch >= 2.6 refuses to load the ESM-2 checkpoints (torch.load now
    defaults to weights_only=True and they contain an argparse.Namespace);
    the run sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1, for this process and the
    ESM extraction it starts. Only use it with checkpoints from a trusted source.

Steps (as in EnzymeHunter.py): ESM-2 3B mean embedding (layer 36) + ResNet-101
features of the ESM-2 650M contact map (contact probability > 0.08) ->
enzyme / non-enzyme classifier (probability > 0.5) -> for enzymes, EC numbers
by maximum separation to the split100 EC cluster centres -> replaced by the EC
of the top TM-Vec hit where DIAMOND identity > 90 and TM-score > 0.9.

Output (--out): tab-separated Entry, Sequence, pred_prob, pred_label,
pred_EC number (0.0.0.0 for non-enzymes), as EnzymeHunter.py writes it.

  python enzymehunter_batch.py --fasta proteins.faa --assets /path/to/assets \\
      --workdir /tmp/eh_$SLURM_JOB_ID --out enzymehunter.tsv --threads 16

--assets holds the Hugging Face model/ and data/ trees (Tonybio/EnzymeHunter).
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

NAME = "query"

# ESM-2 checkpoints hold an argparse.Namespace; PyTorch >= 2.6 needs this to load them
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd):
    log("running: " + " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True)


def setup_workdir(work, assets, fasta):
    if work.exists() and any(work.iterdir()):
        sys.exit(f"--workdir {work} exists and is not empty; every run needs a fresh one")
    for d in ("data/datasets", "data/esm_data", "data/datasets_process/esm2_rep",
              "results/tmp", "results/diamond_tmvec_output"):
        (work / d).mkdir(parents=True, exist_ok=True)
    (work / "model").symlink_to(assets / "model")
    (work / "data/datasets_process/train_dataset_model_embedding").symlink_to(
        assets / "data/datasets_process/train_dataset_model_embedding")
    for f in ("split100.csv", "split100.fasta"):
        (work / "data/datasets" / f).symlink_to(assets / "data/datasets" / f)
    # copy the input with unique, path-safe IDs
    seen, out = set(), open(work / f"data/datasets/{NAME}.fasta", "w")
    with open(fasta) as fh:
        for line in fh:
            if line.startswith(">"):
                pid = line[1:].split()[0]
                if pid in seen or "/" in pid:
                    sys.exit(f"duplicate or unsafe protein ID: {pid}")
                seen.add(pid)
                out.write(f">{pid}\n")
            else:
                out.write(line.strip().replace("*", "").replace(".", "") + "\n")
    out.close()
    return seen


def contact_features(work, assets, ids, max_len, device):
    """ESM-2 650M contact map (> 0.08) -> ResNet-101 (fc removed), joined to the
    ESM-2 3B mean embedding; saved per protein as EnzymeHunter.py does."""
    import esm
    import torch
    import torch.nn as nn
    import torchvision
    from Bio import SeqIO

    cmodel, alphabet = esm.pretrained.load_model_and_alphabet_local(
        str(assets / "model/esm2_model/esm2_t33_650M_UR50D.pt"))
    cmodel = cmodel.eval().to(device)
    convert = alphabet.get_batch_converter()
    resnet = torchvision.models.resnet101()
    resnet.load_state_dict(torch.load(
        assets / "model/diamond_tmvec_database/resnet_model/resnet101-cd907fc2.pth", map_location="cpu"))
    resnet.fc = nn.Identity()
    resnet = resnet.eval().to(device)

    n = 0
    with torch.no_grad():
        for rec in SeqIO.parse(work / f"data/datasets/{NAME}.fasta", "fasta"):
            seq = str(rec.seq)[:max_len]
            _, _, toks = convert([("protein", seq)])
            contacts = cmodel(toks.to(device), repr_layers=[33], return_contacts=True)["contacts"][0]
            cmap = (contacts > 0.08).float()
            emb = resnet(cmap.unsqueeze(0).expand(3, -1, -1).unsqueeze(0)).squeeze(0).cpu()
            esm2 = torch.load(work / f"data/datasets_process/esm2_rep/{rec.id}.pt")["mean_representations"][36]
            torch.save({"label": rec.id, "mean_representations": {36: torch.cat((esm2, emb))}},
                       work / f"data/esm_data/{rec.id}.pt")
            n += 1
            if n % 10000 == 0:
                log(f"contact features: {n} of {len(ids)}")
    if n != len(ids):
        sys.exit(f"contact features written for {n} of {len(ids)} proteins")
    log(f"contact features: {n} of {len(ids)}")


def classify(work, threads, device):
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader
    from model import EnzNonEnzBinary, ProteinDataset

    df = pd.read_csv(work / f"data/datasets/{NAME}.csv", sep="\t")
    loader = DataLoader(ProteinDataset(df, "./data/esm_data"), batch_size=128, shuffle=False,
                        num_workers=threads, pin_memory=True)
    model = EnzNonEnzBinary(256, 64, 0.1).to(device)
    model.load_state_dict(torch.load("./model/train_model/enz_nonenz_pred_model.pt", map_location=device))
    model.eval()
    probs = []
    with torch.no_grad():
        for batch in loader:
            probs.append(model(batch["features"].to(device, non_blocking=True)).cpu())
    df["pred_prob"] = torch.cat(probs).numpy()
    df["pred_label"] = (df["pred_prob"] > 0.5).astype(int)
    df.to_csv(f"./results/tmp/{NAME}_pred_enz_nonenz.csv", sep="\t", index=False)
    enz = df[df["pred_label"] == 1].iloc[:, :2].reset_index(drop=True)
    enz.to_csv(f"./data/datasets/{NAME}_pred_enz.csv", sep="\t", index=False)
    with open(f"./data/datasets/{NAME}_pred_enz.fasta", "w") as out:
        for e, s in zip(enz["Entry"], enz["Sequence"]):
            out.write(f">{e}\n{s}\n")
    log(f"enzymes: {len(enz)} of {len(df)}")
    return df, enz


def maxsep_in_blocks(enz_name, block, device):
    """use_maxsep_pred_ec_number(), one block of proteins at a time."""
    import pickle
    import pandas as pd
    import torch
    from distance_map import get_cluster_center, dist_map_helper
    from evaluate import write_max_sep_choices
    from model import LayerNormNet
    from utils import get_ec_id_dict, load_esm, seed_everything

    dtype = torch.float32
    _, ec_id_dict_train = get_ec_id_dict("./data/datasets/split100.csv")
    model = LayerNormNet(512, 128, device, dtype)
    model.load_state_dict(torch.load("./model/train_model/ec_number_pred_model.pth", map_location=device))
    model.eval()
    with open("./data/datasets_process/train_dataset_model_embedding/split100_model_embedding.pkl", "rb") as f:
        emb_train = pickle.load(f)
    centers = get_cluster_center(emb_train, ec_id_dict_train)
    ecs = list(centers.keys())
    lookup = torch.stack([centers[ec] for ec in ecs]).to(device=device, dtype=dtype)
    ids = list(pd.read_csv(f"./data/datasets/{enz_name}.csv", sep="\t")["Entry"])
    final = open(f"./results/tmp/{enz_name}_maxsep.csv", "w")
    for start in range(0, len(ids), block):
        part = ids[start:start + block]
        with torch.no_grad():
            emb = torch.cat([load_esm(i) for i in part]).to(device=device, dtype=dtype)
            emb_test, _ = model(emb)
            dist = dist_map_helper(part, emb_test, ecs, lookup)
        seed_everything()
        stem = f"./results/tmp/{enz_name}_block"
        write_max_sep_choices(pd.DataFrame.from_dict(dist), stem)
        with open(stem + "_maxsep.csv") as f:
            final.write(f.read())
        log(f"EC assignment: {min(start + block, len(ids))} of {len(ids)}")
    final.close()


def combine(enz_name, threads):
    """combine_maxsep_diamond_tmvec() with checked commands and a left join to TM-Vec."""
    import csv
    import re
    import pandas as pd

    fasta = f"./data/datasets/{enz_name}.fasta"
    dmnd_out = f"./results/diamond_tmvec_output/{enz_name}.tsv"
    tmvec_out = f"./results/diamond_tmvec_output/{enz_name}.txt"
    run(["./model/diamond_tmvec_database/diamond", "blastp", "-d", "./model/diamond_tmvec_database/split100.dmnd",
         "-q", fasta, "-o", dmnd_out, "--quiet", "-p", threads, "--header", "--ultra-sensitive"])
    run(["tmvec-search", "--query", fasta,
         "--tm-vec-model", "./model/diamond_tmvec_database/tm_vec_swiss_model_large.ckpt",
         "--tm-vec-config", "./model/diamond_tmvec_database/tm_vec_swiss_model_large_params.json",
         "--database", "./model/diamond_tmvec_database/bagel_database/db.npy",
         "--metadata", "./model/diamond_tmvec_database/bagel_database/meta.npy",
         "--database-fasta", "./data/datasets/split100.fasta", "--device", "0",
         "--output-format", "tabular", "--output", tmvec_out,
         "--output-embeddings", f"./results/diamond_tmvec_output/{enz_name}_embedding.npy",
         "--protrans-model", "./model/diamond_tmvec_database/prot_t5_xl_uniref50"])

    test_true = pd.read_csv(f"./data/datasets/{enz_name}.csv", sep="\t")
    test_true = test_true.iloc[:, [0, 1]].rename(columns={"EC number": "EC number_true"})
    preds = {}
    with open(f"./results/tmp/{enz_name}_maxsep.csv") as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                ecs = re.findall(r"EC:(\d+\.\d+\.\d+\.(?:n\d+|\d+))", ",".join(row[1:]))
                if ecs:
                    preds.setdefault(row[0], []).extend(ecs)
    test_pred = pd.DataFrame({"Entry": list(test_true["Entry"]),
                              "EC number_pred": [";".join(preds.get(e, [])) for e in test_true["Entry"]]})
    merged = test_true.merge(test_pred, on="Entry")

    with open(dmnd_out) as f:
        lines = f.readlines()
    header = [h.strip() for h in lines[2].strip().split(":")[1].split(",")]
    blast = pd.read_csv(dmnd_out, skiprows=3, sep="\t", header=None)
    blast.columns = header
    split100 = pd.read_csv("./data/datasets/split100.csv", sep="\t")
    dpred = blast.merge(split100, left_on="Subject ID", right_on="Entry").iloc[:, [0, 1, 2, 13]]
    dtop = dpred.sort_values("Percentage of identical matches", ascending=False).groupby("Query ID").head(1)
    dtop = dtop.iloc[:, [0, 2, 3]].rename(columns={"EC number": "EC number_diamond",
                                                   "Percentage of identical matches": "identity",
                                                   "Query ID": "Entry"})
    merged = merged.merge(dtop, on="Entry", how="left")

    tm = pd.read_table(tmvec_out).merge(split100, left_on="database_id", right_on="Entry").iloc[:, [0, 2, 3, 5]]
    ttop = tm.drop_duplicates(subset="query_id", keep="first").rename(
        columns={"EC number": "EC number_tmvec", "query_id": "Entry"}).iloc[:, [0, 2, 3]]
    merged = merged.merge(ttop, on="Entry", how="left")
    merged["EC number"] = merged.apply(
        lambda r: r["EC number_tmvec"] if (r["identity"] > 90 and r["tm-score"] > 0.9) else r["EC number_pred"],
        axis=1)
    merged[["Entry", "EC number"]].to_csv(f"./results/tmp/{enz_name}.csv", sep="\t", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--assets", required=True, help="folder with the Hugging Face model/ and data/ trees")
    ap.add_argument("--workdir", required=True, help="fresh working folder (node-local disk recommended)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1022, help="residues used for contact maps")
    ap.add_argument("--ec-block", type=int, default=2000, help="proteins per EC-assignment block")
    a = ap.parse_args()

    repo = Path(__file__).resolve().parent
    assets, work = Path(a.assets).resolve(), Path(a.workdir).resolve()
    fasta, out = Path(a.fasta).resolve(), Path(a.out).resolve()
    ids = setup_workdir(work, assets, fasta)
    os.chdir(work)
    sys.path.insert(0, str(repo / "src"))

    import numpy as np
    import pandas as pd
    import torch
    from utils import fasta_to_csv

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device: {device}; proteins: {len(ids)}")
    fasta_to_csv(f"./data/datasets/{NAME}.fasta", f"./data/datasets/{NAME}.csv")

    run([sys.executable, repo / "src/extract.py", assets / "model/esm2_model/esm2_t36_3B_UR50D.pt",
         f"./data/datasets/{NAME}.fasta", "./data/datasets_process/esm2_rep", "--include", "mean"])
    missing = [i for i in ids if not (work / f"data/datasets_process/esm2_rep/{i}.pt").exists()]
    if missing:
        sys.exit(f"ESM-2 3B embeddings missing for {len(missing)} proteins, e.g. {missing[:3]}")

    contact_features(work, assets, ids, a.max_len, device)
    df, enz = classify(work, a.threads, device)

    if len(enz):
        maxsep_in_blocks(f"{NAME}_pred_enz", a.ec_block, device)
        combine(f"{NAME}_pred_enz", a.threads)
        ec = pd.read_csv(f"./results/tmp/{NAME}_pred_enz.csv", sep="\t")
    else:
        ec = pd.DataFrame(columns=["Entry", "EC number"])
    merged = df.merge(ec, on="Entry", how="left")
    merged["pred_EC number"] = np.where(merged["pred_label"] == 1, merged["EC number"], "0.0.0.0")
    merged[["Entry", "Sequence", "pred_prob", "pred_label", "pred_EC number"]].to_csv(out, sep="\t", index=False)
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
