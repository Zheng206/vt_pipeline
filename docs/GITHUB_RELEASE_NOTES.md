# GitHub staging notes

This is a code-only staging copy, not a fully executable release bundle. It omits generated results, raw imaging/event data, local input paths, and all resource payloads pending rights and data-use review.

Before making the repository public:

- Confirm permission to publish the cohort split metadata in `config/participants.csv`.
- Confirm project-code ownership and select an appropriate license; do not imply third-party assets are covered by it.
- Resolve redistribution terms for every resource in `resources/README.md`, especially the ProMises source and subject-derived surfaces. Keep attribution and license notices with any authorized files.
- Confirm that no private data, credentials, local paths, or generated results have been added to the staging copy.
- Restore authorized runtime resources and run focused tests plus the documented smoke test before describing the repository as reproducible.

The workspace containing this staging directory has no Git metadata. This directory has its own `.gitignore`; initialize a Git repository here only after the release checks above are complete.
