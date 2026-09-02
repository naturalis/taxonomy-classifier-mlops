# Architecture diagrams

Mermaid diagrams of the blueprint. They render on GitHub and in VS Code with the Markdown
Mermaid extension (included in the devcontainer).

## System context

How a consumer uses the blueprint end to end.

```mermaid
flowchart LR
  user([Researcher / AI agent])
  refdb[(Reference database\nconsumer-supplied)]
  subgraph Repo[taxonomy-classifier-mlops]
    infra[Terraform\ninfra/]
    pkg[Package + components]
    jobs[Job configs]
    docs[Docs / ADRs / diagrams]
  end
  aml[Azure ML workspace]

  user --> Repo
  infra -->|provisions| aml
  refdb -->|validated + ingested| jobs
  jobs -->|az ml job| aml
  aml -->|metrics report| user
  docs -. guides .- user
```

## The four pipeline stages

Each stage is an Azure ML component driven by a typed contract.

```mermaid
flowchart LR
  %% external inputs / outputs (artifacts)
  refIn[(Reference: sequences + labels<br/>AGTAA... · Fungi;...;A.niger)]
  qIn[(Query: sequences only<br/>AGTAA... · no labels)]
  gtIn[(Ground-truth: verified labels<br/>mock communities, known composition<br/>researcher-reviewed & approved)]
  baseIn[(BLAST / LCA baseline<br/>classical predictor, benchmarked vs model)]
  rep[(report/<br/>metrics)]

  subgraph DS[1 · Dataset]
    direction TB
    dref[reference mode<br/>crop · clean · dedup · split]
    dq[query mode<br/>crop · validate · same config as reference]
    dgt[ground_truth mode<br/>clean labels · match each row to the<br/>query dataset by id/sequence_hash<br/>· coverage gate · same config as reference]
  end

  subgraph TR[2 · Training]
    tr[fine-tune selected DNA foundation model<br/>e.g. OmniDNA · multi-rank heads]
  end

  subgraph INF[3 · Inference]
    inf[batch score sequences]
  end

  subgraph EV[4 · Evaluation]
    ev[score model vs<br/>baseline and truth]
  end

  refIn --> dref
  qIn --> dq
  gtIn --> dgt
  baseIn --> dgt

  dref -->|curated table + splits<br/>+ preprocessing_config| tr
  tr -->|model| inf
  dq -->|query_sequences| inf
  inf -->|predictions.jsonl| ev
  dgt -->|ground_truth_labels + cleaned baseline<br/>+ validation_report| ev
  ev -->|metrics report| rep

  classDef art fill:#e8f0fe,stroke:#4285f4,color:#111;
  class refIn,qIn,gtIn,baseIn,rep art
  style DS fill:#fdf3bf,stroke:#e0b400,color:#111
  style TR fill:#fdf3bf,stroke:#e0b400,color:#111
  style INF fill:#fdf3bf,stroke:#e0b400,color:#111
  style EV fill:#fdf3bf,stroke:#e0b400,color:#111
```

## Parity by artifact

Query cropping and ground-truth label cleaning consume the reference stage's artifacts so the
model never sees train/serve skew.

```mermaid
flowchart TB
  ref[Dataset reference mode] --> cfg[preprocessing_config.json]
  ref --> rare[rare-collapse artifact]
  cfg --> q[Query cropping]
  cfg --> t[Training transform]
  rare --> gtc[Ground-truth label cleaning]
  cfg -. same crop .-> gtc
```

## Infrastructure topology

Provisioned by the Azure ML Terraform stack (`infra/aml-workspace`).

```mermaid
flowchart TB
  rg[Resource group]
  rg --> ws[Azure ML workspace]
  rg --> id[User-assigned identity]
  rg --> st[Storage account]
  rg --> acr[Container registry]
  rg --> kv[Key Vault]
  rg --> law[Log Analytics]
  rg --> ai[Application Insights]
  ws --> cc[Compute clusters]
  ws --> ds[Datastores\nconsumer storage]
  id -. RBAC .-> ws
```

## Quality gates (local)

GitHub Actions is not enabled in the organization, so no CI workflows are committed. Quality
gates run locally (and in the devcontainer) before pushing:

```mermaid
flowchart LR
  dev[Local change] --> pc[pre-commit:\nblack, flake8, isort, bandit, mypy, gitleaks]
  pc --> ut[pytest:\nunit + data + output]
  tf[infra/** changed] --> tfval[terraform fmt + validate]
  spec[job specs] --> azval[az ml job validate\nagainst a workspace]
```
