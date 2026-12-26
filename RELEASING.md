# Releasing pyhough

The Tests workflow runs on every pull request and push to main, using Python
3.9 and 3.12 on Ubuntu 24.04. The Publish to PyPI workflow is manual.

## One-time setup (repository and PyPI maintainer)

1. In **GitHub Settings > Environments**, create the environment named
   `pypi`; restrict its deployment branches to the branch `main`.
2. In **PyPI > Your projects > pyhough > Manage > Publishing**, add a
   GitHub Actions Trusted Publisher with:
   - Owner: `andrew-l-miller`
   - Repository: `pyhough`
   - Workflow filename: `release.yml`
   - Environment: `pypi`

No API token or repository secret is needed. The release workflow has write
permission only in the jobs that record the release and create its GitHub
release, and OIDC permission only in the publishing job.

## Release

In [GitHub Actions](https://github.com/andrew-l-miller/pyhough/actions),
select **Publish to PyPI > Run workflow**, choose the main branch and one
of patch (default), minor, or major.

Leave **dry_run** checked to test and build the proposed version without
changing GitHub or publishing. Once the dry run passes, uncheck it in a
new run to release.

The workflow runs the test matrix, computes the new version of pyhough in
pyproject.toml, verifies that the version is newer than existing stable
PyPI releases, builds and checks the wheel and source distribution, commits
the version bump and tags that commit, publishes to PyPI using Trusted
Publishing, and creates a GitHub release.

A release will stop without publishing if tests, build checks, version
validation, or the atomic git push fail. If publishing fails after the
version commit and tag are pushed, fix the issue and re-run failed jobs
of that same run (don't start a new version bump). If any file was already
uploaded, inspect the PyPI release before retrying. GitHub branch/tag
protection rules may also prevent the version commit; the release will not
bypass them.

After a successful release, run `git pull --ff-only` in your local main
checkout to retrieve the automated version change.
