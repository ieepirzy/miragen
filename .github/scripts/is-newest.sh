#!/bin/bash
# May this commit publish images? Exit 0: it is its branch's newest one, or a tag.
# 1: the branch has moved on. 2: GitHub did not say.
[ "$GITHUB_REF_TYPE" = tag ] && exit 0
newest=$(gh api "repos/$GITHUB_REPOSITORY/git/ref/heads/$GITHUB_REF_NAME" --jq .object.sha) || exit 2
[ -n "$newest" ] || exit 2
[ "$newest" = "$GITHUB_SHA" ] && exit 0
echo "$GITHUB_REF_NAME is at $newest by now"
exit 1
