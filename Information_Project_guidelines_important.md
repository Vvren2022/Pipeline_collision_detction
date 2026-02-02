# ENGINEERING GUIDE

## 1. Purpose & Scope

### 1.1 Goal of This Document
This document defines the **engineering guidelines, architectural decisions, and testing strategy** for this project.

Its primary goals are:
- Provide a **shared understanding** of how the system is structured
- Define **clear boundaries and responsibilities** between components
- Establish **pragmatic rules** for architecture, testing, and development
- Enable **safe refactoring and incremental improvement** over time

This document is intended to be **practical and lightweight**, not a theoretical or enterprise-level architecture specification.

---

### 1.2 Project Context
This project is a **small-to-medium-sized backend system** focused on:
- A clearly defined processing pipeline
- AI-based detection and post-processing
- A limited number of contributors
- Rapid iteration with a strong focus on correctness and stability

The architecture is designed to:
- Be understandable by any developer joining the project
- Avoid unnecessary abstraction layers
- Scale *only when real needs arise*, not prematurely

---

### 1.3 What This Project Explicitly Is *Not*
To avoid architectural over-engineering, this project intentionally does **not** aim to be:

- A full enterprise or microservice architecture
- A generic framework or reusable platform
- A highly distributed or event-heavy system
- A system optimized for extreme scale from day one

Design decisions are driven by **actual requirements**, not by theoretical best practices.

---

### 1.4 Quality Goals
The following quality goals guide all engineering decisions:

1. **Stability over Features**  
   A correct and stable system is more valuable than adding features quickly.

2. **Testability over Abstraction**  
   Code must be easy to test. If a design makes testing difficult, the design should be reconsidered.

3. **Clarity over Cleverness**  
   Readable and explicit code is preferred over clever or overly compact solutions.

4. **Incremental Improvement**  
   The system should allow gradual refinement without large rewrites.

---

## 2. System Overview

### 2.1 High-Level System Flow
At a high level, the system follows a **linear and explicit processing flow**:

1. External request enters through the API layer
2. Input data is prepared and validated
3. Data is processed through a detection pipeline
4. Results are post-processed and refined
5. Final output is returned or persisted

Each step has a **single, well-defined responsibility**.

---

### 2.2 Current Architecture Summary
The system is structured around a **pipeline-oriented backend** with:

- A FastAPI-based entry point
- A task and processing layer
- A modular detection engine
- A post-processing stage for refinement and filtering

The architecture favors **composition over inheritance** and **explicit data flow over hidden coupling**.

---

### 2.3 Main Components & Responsibilities

- **API Layer**
  - Receives external requests
  - Performs input validation
  - Triggers processing tasks
  - Maintains backward compatibility

- **Processing / Task Layer**
  - Coordinates the processing flow
  - Connects preprocessing, detection, and post-processing
  - Does not contain heavy business logic

- **Detection Engine**
  - Encapsulates AI-based detection logic
  - Supports multiple detection strategies
  - Produces standardized detection results

- **Post-Processing**
  - Filters, merges, and refines detection outputs
  - Applies domain-specific cleanup and corrections

- **Shared Utilities**
  - Stateless helper functions
  - Reusable logic without side effects

---

### 2.4 Data Flow Overview
Data flows **strictly in one direction**:

Input → Preprocessing → Detection → Post-Processing → Output

Rules:
- No component may implicitly modify upstream data
- All transformations must be explicit
- Data structures passed between steps must be well-defined

This makes the system easier to debug, test, and reason about.

---

## 3. Pragmatic Architecture Principles

### 3.1 Keep It Simple
Simplicity is a deliberate design choice.

- Prefer simple modules over generic frameworks
- Avoid abstractions that are not immediately useful
- Introduce complexity only when a real need exists

---

### 3.2 Testability Over Abstraction
Testability is the primary architectural constraint.

- Code should be testable without real external systems
- Dependencies must be injectable
- If a component is hard to test, its design is considered flawed

---

### 3.3 Explicit Data Flow
The system avoids hidden state and implicit behavior.

- No global mutable state
- No implicit configuration loading deep in the code
- Inputs and outputs are always visible and traceable

---

### 3.4 Replaceability Only Where Needed
Not every component must be replaceable.

- Replaceability is applied **selectively**
- Core logic should remain simple and direct
- Interfaces are introduced only where alternatives are realistic

---

### 3.5 No Hidden Coupling
Components must not rely on undocumented assumptions.

- No side effects across module boundaries
- No reliance on import-time behavior
- No “magic” configuration or runtime mutation

---

## 4. Simplified Architecture Structure

### 4.1 API Layer (FastAPI Entry Points)
The API layer acts as the **single entry point** into the system.

Responsibilities:
- Request validation
- Authentication (if applicable)
- Triggering processing logic
- Returning structured responses

The API layer must **not** contain business logic.

---

### 4.2 Task & Processing Layer
This layer orchestrates the processing steps.

Responsibilities:
- Connect preprocessing, detection, and post-processing
- Handle task-level concerns (e.g. async execution)
- Maintain clear control flow

It should remain thin and coordination-focused.

---

### 4.3 Detection Engine
The detection engine encapsulates all detection logic.

Responsibilities:
- Execute detection strategies
- Normalize detection outputs
- Hide model-specific details from the rest of the system

This is the **primary extension point** of the system.

---

### 4.4 Post-Processing Pipeline
Post-processing refines raw detection outputs.

Responsibilities:
- Filtering and cleanup
- Duplicate removal
- Geometry or mask refinement
- Domain-specific adjustments

Post-processing must be deterministic and testable.

---

### 4.5 Shared Utilities & Helpers
Shared utilities are:
- Stateless
- Deterministic
- Free of I/O and side effects

They may be instantiated directly and do not require dependency injection.

---


## 5. Minimal Design Patterns Used

This project intentionally uses **only a small set of well-understood design patterns**.
Patterns are applied **only where they provide clear value** in readability, testability, or extensibility.

No pattern is used “by default”.

---

### 5.1 Strategy Pattern (Detection Models Only)
The Strategy Pattern is used exclusively in the **detection layer**.

**Why here:**
- Multiple detection approaches exist (e.g. different AI models)
- Only one strategy is active at a time
- Selection may change based on configuration or feature flags

**Rules:**
- Each detection strategy must expose a common interface
- The rest of the system must not depend on model-specific details
- Strategies must return a standardized result structure

This allows:
- Easy experimentation
- Safe replacement of models
- Isolated testing of detection logic

---

### 5.2 Pipeline Pattern (Pre- & Post-Processing)
The Pipeline Pattern is used for:
- Preprocessing steps
- Post-processing steps

Each pipeline consists of **simple, ordered steps**.

**Rules:**
- Each step performs exactly one transformation
- Steps must be deterministic
- Steps must not depend on global state
- Steps must be individually testable

This pattern improves:
- Readability
- Debuggability
- Incremental extension without refactoring existing code

---

### 5.3 Adapter Pattern (External Models & Tools)
The Adapter Pattern is used when interacting with:
- External AI models
- Third-party libraries
- Tools that do not match the internal data structures

**Purpose:**
- Shield the core system from external API changes
- Normalize inputs and outputs
- Contain third-party complexity

Adapters must:
- Be thin
- Contain no business logic
- Convert external formats into internal representations

---

### 5.4 Why We Avoid Other Patterns
The following patterns are intentionally **not used** at this stage:

- Factory hierarchies
- Service locators
- Event buses
- Heavy domain-driven abstractions

**Reason:**
- They increase cognitive load
- They complicate testing
- They provide little benefit for the current project size

Patterns may be introduced later **only if a concrete problem demands it**.

---

## 6. Core Data & Type Conventions

Consistent data structures and type usage are essential for correctness and testability.

This section defines **mandatory conventions**.

---

### 6.1 Core Data Structures
All detection-related logic must use a **single, standardized result structure**.

Example responsibilities of a core result structure:
- Store bounding boxes or masks
- Store confidence scores
- Store labels or classes
- Be serializable
- Be independent of any specific model

**Rules:**
- No raw model outputs outside adapters
- No ad-hoc dictionaries for core data exchange
- All pipeline steps operate on well-defined structures

---

### 6.2 Type Conventions & Naming
The project follows explicit type conventions:

- Use type hints everywhere
- Prefer concrete types over `Any`
- Use meaningful variable names over short aliases
- Avoid implicit type conversions

**Naming rules:**
- Classes: `PascalCase`
- Functions and variables: `snake_case`
- Constants: `UPPER_SNAKE_CASE`

---

### 6.3 Time, IDs & Numeric Values
To avoid subtle bugs, the following rules apply:

- **Time**
  - Always UTC
  - Explicit timezone-aware timestamps
  - No local time conversions inside core logic

- **IDs**
  - Use stable, explicit identifiers
  - Do not overload IDs with semantic meaning

- **Numeric values**
  - Be explicit about units
  - Avoid magic numbers
  - Document thresholds and constants

---

### 6.4 Validation Rules
Validation must happen **as early as possible**.

**Rules:**
- API layer validates external input
- Core logic assumes validated input
- Invalid states should fail fast
- Silent correction of invalid data is forbidden

Validation logic must be:
- Deterministic
- Testable
- Explicitly documented

---

## 7. Encoding & Data Safety

Encoding issues are a common source of subtle bugs.
This project enforces a **single encoding policy**.

---

### 7.1 UTF-8 as System Standard
UTF-8 is the **only supported encoding**.

Applies to:
- API input/output
- Files
- Logs
- Configuration
- Database interaction (if applicable)

No component may assume a different encoding.

---

### 7.2 Common Encoding Problems
Typical sources of encoding issues include:
- Files created on Windows systems
- CSV or text-based exports
- Third-party data sources
- Mixed encoding in logs

These issues must be handled explicitly, not implicitly.

---

### 7.3 Defensive Handling & Error Reporting
When reading external data:
- Encoding must be specified explicitly
- Errors must be detected early
- Encoding-related failures must be logged clearly

**Rules:**
- Do not silently replace invalid characters
- Do not guess encoding
- Fail fast with a clear error message

---

## 8. Configuration & Feature Flags

Configuration exists to control behavior **without code changes**.

---

### 8.1 What Is Configurable
The following aspects may be configurable:
- Detection strategy selection
- Thresholds and tuning parameters
- Feature flags (e.g. old vs enhanced pipeline)

Configuration should be:
- Explicit
- Documented
- Loaded at application startup

---

### 8.2 What Is Intentionally Hardcoded
Some values are intentionally hardcoded to:
- Reduce complexity
- Avoid accidental misconfiguration
- Preserve system stability

Hardcoded values must be:
- Documented
- Centralized
- Easy to change if requirements evolve

---

### 8.3 Feature Flags (Old vs Enhanced Pipeline)
Feature flags are used to:
- Switch between legacy and enhanced implementations
- Enable gradual rollout
- Allow safe fallback paths

**Rules:**
- Feature flags must be simple boolean switches
- No nested or dynamic flag logic
- Default behavior must be safe and stable

---

### 8.4 Safe Defaults
All configuration options must define safe defaults.

Safe defaults:
- Favor correctness over performance
- Favor stability over experimentation
- Prevent accidental misuse

A system with missing configuration must still behave predictably.

---


## 9. Testing Strategy (Pragmatic & Unit-Test-First)

Testing is a **core development tool**, not a formality.
Tests exist to:
- Catch bugs early
- Enable confident refactoring
- Clarify expected behavior
- Provide fast feedback during development

This project follows a **pragmatic, unit-test-first approach**.

---

### 9.1 Testing Philosophy
The guiding principles for testing are:

- Tests protect **logic**, not frameworks
- Tests should be **easy to read and maintain**
- Fewer meaningful tests are better than many shallow tests
- If a test is hard to write, the design is likely flawed

Tests are treated as **architecture feedback**.

---

### 9.2 Unit Tests as First-Class Citizens
Unit tests are written **before or alongside implementation** for core logic.

**Rules:**
- Unit tests focus on one component in isolation
- No real external systems (network, filesystem, models)
- Deterministic inputs → deterministic outputs
- Tests must run fast

Unit tests define the expected behavior of:
- Processing steps
- Selection logic
- Filtering and transformation logic
- Mathematical or geometric calculations

---

### 9.3 What We Test
Unit tests are mandatory for:

- Preprocessing steps
- Detection strategy selection logic
- Post-processing steps (filtering, merging, NMS, thresholds)
- Geometry and intersection calculations
- Any logic with edge cases or thresholds

These areas are expensive to debug manually and benefit most from tests.

---

### 9.4 What We Do *Not* Test
The following are intentionally **not unit-tested**:

- FastAPI routing and request wiring
- Celery or task queue infrastructure
- Third-party library internals
- Simple data containers without logic
- Trivial getters or setters

These parts are covered indirectly through integration or manual testing.

---

### 9.5 Test Naming & Structure
Tests must follow a clear structure:

- Arrange → Act → Assert
- One logical behavior per test
- Descriptive test names

**Naming convention:**
test_<component><scenario><expected_result>

Example:
test_nms_overlapping_boxes_keeps_highest_score


---

## 10. Mocking & Test Infrastructure

Mocks are a **tool**, not a default.
They are used only when required to isolate logic.

---

### 10.1 Mock-Friendly Design Rules
To enable easy mocking:

- External dependencies must be injected
- Components must not create their own dependencies
- No hidden imports of configuration or services

If a component requires heavy mocking, its design should be revisited.

---

### 10.2 Dependency Injection for Tests
Dependencies are injected via constructors or function parameters.

**Rules:**
- The component under test must not create external clients
- Test code controls all dependencies
- Mocks are passed in at creation time

This allows:
- Simple test setup
- No patching or monkey-patching
- Predictable behavior

---

### 10.3 When to Mock and When Not
Mock **only** when:
- The dependency is external
- The dependency is slow or non-deterministic
- The dependency introduces side effects

Do **not** mock:
- Simple value objects
- Pure utility functions
- Deterministic internal logic

Prefer real data structures over mocks whenever possible.

---

### 10.4 Deterministic Test Data
All test data must be deterministic.

**Rules:**
- No randomness without fixed seeds
- No time-dependent logic without explicit control
- No reliance on system state

Tests must produce the same result every time they run.

---

## 11. Development Workflow

The development workflow is designed to encourage:
- Small, safe changes
- Continuous verification
- Early detection of errors

---

### 11.1 Feature Development Flow
The recommended flow for implementing a feature:

1. Clarify expected behavior
2. Write unit tests for the core logic
3. Implement the minimal code to satisfy tests
4. Refactor for clarity and simplicity
5. Commit with tests passing

This flow applies to both new features and bug fixes.

---

### 11.2 Test → Code → Refactor Loop
Development follows an iterative loop:

Write Test → Write Code → Refactor → Repeat

Rules:
- Never refactor without tests
- Never change behavior without updating tests
- Tests define the contract of the code

---

### 11.3 When a Feature Is “Done”
A feature is considered done when:

- All relevant unit tests exist and pass
- Code follows project conventions
- No unused or dead code remains
- Behavior is documented through tests

“Works on my machine” is not a valid definition of done.

---

## 12. Stabilization & Quality Gates

Stabilization is a **distinct phase**, not an afterthought.

---

### 12.1 When We Enter Stabilization
The project enters stabilization when:

- Core functionality is implemented
- Feature development slows down
- Focus shifts to reliability and correctness

During stabilization:
- No new features without strong justification
- Priority is bug fixing and test coverage

---

### 12.2 Required Test Coverage (Realistic Targets)
Coverage targets are **guidelines**, not goals by themselves.

- Core logic: high coverage expected
- Glue code: lower coverage acceptable
- Infrastructure code: minimal coverage

Coverage gaps must be **intentional and documented**.

---

### 12.3 Bug Fix & Regression Rules
Every bug fix must:

- Reproduce the bug with a failing test
- Fix the implementation
- Ensure the test passes

This prevents regressions and builds long-term confidence.

---

### 12.4 Production Readiness Criteria
The system is considered production-ready when:

- All critical logic is covered by tests
- No known critical bugs remain
- Configuration defaults are safe
- Behavior is predictable and documented

Production readiness is about **confidence**, not perfection.

---
## 13. Tooling & Dependencies

Tooling and dependencies are chosen to **support development**, not to drive architecture.
Every tool must justify its existence.

---

### 13.1 Dependency Selection Criteria
New dependencies may only be introduced if they:

- Solve a clearly defined problem
- Are actively maintained
- Have acceptable documentation and community support
- Do not introduce unnecessary complexity

Before adding a dependency, consider:
- Can the problem be solved with existing code?
- Is the dependency small and focused?
- What is the long-term maintenance cost?

---

### 13.2 Outdated vs Maintained Tools
Dependencies must be reviewed periodically.

**Rules:**
- Avoid unmaintained or abandoned libraries
- Pin versions explicitly
- Document why a dependency exists

If a dependency becomes outdated:
- Assess impact
- Decide to upgrade, replace, or remove
- Document the decision

---

### 13.3 Upgrade & Refactoring Strategy
Upgrades should be incremental and controlled.

**Rules:**
- Upgrade one dependency at a time
- Run tests after every upgrade
- Avoid large, multi-dependency jumps

Refactoring must:
- Be test-backed
- Preserve behavior
- Improve clarity or maintainability

---

## 14. Documentation Rules

Documentation exists to **support development**, not to create overhead.

---

### 14.1 What Must Be Documented
The following must be documented:

- Architectural decisions that affect multiple components
- Non-obvious behavior or constraints
- Public interfaces and data structures
- Configuration options and defaults

Trivial or self-explanatory code does not require documentation.

---

### 14.2 Test Documentation in Git
Tests are a form of documentation.

**Rules:**
- Test names must describe behavior
- Complex test scenarios require docstrings
- Edge cases must be explicitly documented

Test-related documentation must live close to the code.

---

### 14.3 Keeping Docs in Sync with Code
Outdated documentation is worse than missing documentation.

**Rules:**
- Update documentation as part of the same change
- Treat documentation changes like code changes
- Review documentation in pull requests

---

## 15. Known Limitations & Future Improvements

This section captures **intentional trade-offs** and planned evolution.

---

### 15.1 Current Technical Limitations
Known limitations may include:
- Simplified architecture decisions
- Limited configurability
- Manual steps during development

These limitations are accepted intentionally to keep the system simple.

---

### 15.2 Planned Improvements
Future improvements may include:
- Additional detection strategies
- Improved post-processing techniques
- Extended configuration options
- Performance optimizations

Improvements should be driven by **real needs**, not speculation.

---

### 15.3 When Architecture Rules May Be Extended
Architecture rules may be revisited when:
- The team grows
- The system becomes significantly more complex
- New requirements emerge

Until then, simplicity remains the priority.

---

## 16. Appendix

---

### 16.1 Glossary
**Pipeline**  
A sequence of processing steps where each step transforms the data.

**Detection Strategy**  
A concrete implementation of a detection approach.

**Post-Processing**  
Operations applied after detection to refine results.

**Stabilization Phase**  
A development phase focused on reliability and bug fixing.

---

### 16.2 Design Decisions (Lightweight ADRs)
Significant design decisions should be recorded briefly:

- Decision
- Context
- Rationale
- Consequences

These records help future developers understand *why* something was done.

---

### 16.3 References
References may include:
- Internal documentation
- External libraries
- Relevant technical articles

Only include references that are directly relevant to the project.

---

