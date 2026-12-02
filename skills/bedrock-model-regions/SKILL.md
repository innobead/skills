---
name: bedrock-model-regions
description: >-
  Query which AWS Bedrock regions serve specific foundation models and Global or
  Geographic cross-region inference profiles (e.g., OpenAI Sol, Amazon Ergo,
  Kimi, GLM, Grok, Claude), and inspect inference profile destination routing
  ARNs using the local AWS CLI. Use when the user asks which AWS regions
  support or serve specific Bedrock models or global inference profiles.
---

# Bedrock Model Regions

Check which enabled AWS Regions expose specific Amazon Bedrock foundation models and system-defined inference profiles (`global.*`, `us.*`, `eu.*`, `in.*`, etc.), and inspect destination routing ARNs.

## Prerequisites

- Local `aws` CLI configured with credentials and permissions for:
  - `bedrock:ListInferenceProfiles`
  - `bedrock:GetInferenceProfile`
  - `bedrock:ListFoundationModels`
  - `ec2:DescribeRegions`
- Note: Running `aws` CLI typically requires `BypassSandbox: true` when executed from a sandboxed environment without `~/.aws` or network access.

## Usage

Run [query_bedrock_models.py](./scripts/query_bedrock_models.py) from the skill directory (or pass its full path) with one or more case-insensitive model/provider filters:

```bash
# Check specific models across all enabled AWS regions in your account
python3 scripts/query_bedrock_models.py "ergo 1.0" "kimi k3.1" "glm 5.3" "grok 4.7"

# Check only global.* inference profiles (faster with --profiles-only)
python3 scripts/query_bedrock_models.py openai sol --global-only --profiles-only

# Limit to specific regions
python3 scripts/query_bedrock_models.py "ergo 1.0" --regions us-east-1,ap-south-1

# Inspect destination routing ARNs for a specific inference profile
python3 scripts/query_bedrock_models.py --inspect global.openai.gpt-6.2-sol

# Output structured JSON
python3 scripts/query_bedrock_models.py "kimi k3.1" --format json
```

## Source Regions vs. Destination Regions

- **Source regions**: Regions where you can call the inference profile endpoint (reported per profile by this script).
- **Destination regions**: Regions where Bedrock routes and executes inference. For `global.*` profiles, `get-inference-profile` returns an empty-region ARN (`arn:aws:bedrock:::foundation-model/...`), indicating Bedrock routes dynamically across all supported commercial AWS Regions worldwide rather than enumerating fixed destination regions.

## Output Format

Present results to the user in a clean bulleted list grouped by model (default `--format list` output).
