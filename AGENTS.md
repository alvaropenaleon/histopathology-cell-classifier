# Engineering guidelines

## Workflow

- Read the assigned GitHub issue, acceptance criteria, comments and dependencies before starting work. Verify that blocking issues have been resolved.
- Inspect the working tree, relevant source code and project documentation. Preserve existing changes.
- Keep changes focused on the assigned issue. Prefer small, independently reviewable changes.
- Present a concise implementation plan before substantial changes. Obtain maintainer approval before proceeding.
- Use an isolated issue-specific branch or worktree based on the approved integration branch.
- Update the GitHub Project status to In Progress when implementation begins and In Review when the pull request is ready.
- Raise conflicting requirements, unresolved dependencies and material uncertainties before proceeding.
- Do not merge pull requests, close issues or begin unrelated work without maintainer approval.

## Design

- Follow the established architecture, conventions and documented technical decisions.
- Prefer simple, maintainable solutions over unnecessary abstractions or infrastructure.
- Reuse existing components and dependencies where appropriate.
- Maintain clear component boundaries, explicit contracts and separation of concerns.
- Preserve backwards compatibility unless a breaking change has been approved.

## Quality and verification

- Reproduce defects before fixing them where practical. Verify the underlying cause rather than treating symptoms.
- Add or update tests for changed behaviour, regression risks and relevant failure conditions.
- Run the relevant build, linting, type-checking and testing commands documented in the repository.
- Verify affected runtime behaviour and user interfaces where applicable.
- Measure performance before and after optimisation using reproducible workloads.
- Never fabricate test results, benchmarks, statistical observations or implementation evidence.
- Report failed, skipped and outstanding checks explicitly.

## Security and data integrity

- Validate external inputs and preserve data integrity.
- Keep credentials, secrets, private data and large generated artefacts out of version control. Retain appropriate test fixtures and reproducibility metadata.
- Respect software licences, dataset permissions and contributor attribution.
- Obtain approval before destructive operations, material architectural changes, unauthorised external publication, infrastructure provisioning or expenditure.

## Collaboration and delivery

- Use subagents when authorised and beneficial. Assign clear responsibilities and avoid overlapping edits.
- Verify delegated work before incorporating it.
- Write documentation in plain British English.
- Stage relevant changes, create focused commits and push authorised issue branches as part of approved implementation work.
- Prepare focused pull requests referencing the assigned issue.
- Report changed files, technical decisions, verification results, limitations and outstanding work.
- The maintainer retains final approval over integration and production releases.

## Documentation

- Create and maintain documentation incrementally alongside implementation.
- Maintain `docs/architecture.md` to describe the current system architecture, component boundaries, data flows and operational constraints.
- Record significant architectural decisions in `docs/adr/` when they are made, including context, alternatives, rationale and consequences.
- Update relevant documentation within the same pull request as the implementation change.
- Distinguish implemented functionality from proposed architecture and unverified assumptions.
- Document actual test results, performance measurements and known limitations.
- Avoid speculative documentation, redundant planning files and unnecessary administrative overhead.