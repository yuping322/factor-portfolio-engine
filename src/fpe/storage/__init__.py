"""Storage backends for Run Bundles beyond the local filesystem
(implementation-plan.md W-O-3/W-O-4).

kernel/artifacts.py's LocalRunStore remains the default for local
development: it can rely on os.replace() for atomic staging-directory-to-
final-directory publication because a POSIX filesystem supports atomic
directory rename. Object stores (S3, MinIO) do not — there is no atomic
"rename a prefix" operation. object_store.py implements the alternative
strategy this project's target architecture calls for instead: write every
object directly to its final key, and write manifest.json *last* as the
commit marker. A reader that finds objects under a run_id prefix but no
manifest.json must treat that run as incomplete, not partially valid.

The reference ObjectStoreBackend (LocalFilesystemBackend) is a real, tested
implementation of that Protocol backed by the local filesystem — useful on
its own, and a template for a real S3/MinIO backend implementing the same
three methods. This repository has no live object-store credentials to
integrate against, so no S3 client is included or claimed to have been
exercised against real infrastructure.
"""
