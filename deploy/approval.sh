#!/usr/bin/env bash
# Turn the human approval before each deploy on or off (GitHub environment "production").
#   deploy/approval.sh on [github-user]   # deploys wait for that user's "Approve" (default: you)
#   deploy/approval.sh off                # fully automatic: CI gate, model gates, smoke test, rollback
#   deploy/approval.sh                    # show the current setting
# Off is what the course asks for ("deployment without manual intervention"); on is a safety catch,
# e.g. in the days before a demo. Either way a deploy only goes live after its smoke test passes.
set -euo pipefail
cd "$(dirname "$0")/.."
source deploy/config.env
ENV_API="repos/$GITHUB_REPO/environments/production"

case "${1:-show}" in
  on)
    user=${2:-$(gh api user --jq .login)}
    id=$(gh api "users/$user" --jq .id)
    echo "{\"reviewers\": [{\"type\": \"User\", \"id\": $id}], \"deployment_branch_policy\": {\"protected_branches\": true, \"custom_branch_policies\": false}}" |
      gh api -X PUT "$ENV_API" --input - >/dev/null
    echo "approval ON: each deploy waits for $user to approve it in GitHub Actions" ;;
  off)
    echo '{"reviewers": [], "deployment_branch_policy": {"protected_branches": true, "custom_branch_policies": false}}' |
      gh api -X PUT "$ENV_API" --input - >/dev/null
    echo "approval OFF: deploys run automatically after the pipeline passes" ;;
  show) ;;
  *) echo "usage: deploy/approval.sh [on [github-user] | off]"; exit 2 ;;
esac
gh api "$ENV_API" --jq '"production: approvers = " + ([.protection_rules[]? | select(.type == "required_reviewers") | .reviewers[].reviewer.login] | if length == 0 then "none (automatic)" else join(", ") end)'
