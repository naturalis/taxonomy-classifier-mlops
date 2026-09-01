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
  raw[(Reference sequences)] --> dataset
  query[(Query sequences)] --> datasetq

  subgraph dataset[Dataset: reference mode]
    d1[crop + validate] --> d2[clean labels] --> d3[dedup + split + subsample]
  end
  subgraph datasetq[Dataset: query mode]
    q1[crop + validate]
  end

  dataset -->|curated table + splits\n+ preprocessing_config| training
  training -->|model| inference
  datasetq -->|query_sequences| inference
  inference -->|predictions.jsonl| evaluation
  truth[(Ground-truth labels)] --> gt[Dataset: ground_truth mode\nreferential validation] --> evaluation
  evaluation -->|metrics report| report[(report/)]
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
