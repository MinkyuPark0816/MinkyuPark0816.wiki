# Adding Support for a New ATen Operator in PyTorchSim

## Overview

This wiki describes how to add support for a new **ATen operator** in PyTorchSim’s **MLIR-based execution path**.

We use a dummy operator, `torch._foobar()`, as a minimal example.  
Although `_foobar` has trivial semantics, it still exercises the full integration flow:

- defining an MLIR template
- adding a custom lowering
- registering the lowering
- validating correctness with a test

The same workflow applies to real-world ATen operators. Later sections discuss additional considerations such as shape inference, layout handling, multi-output ops, and fusion boundaries.

---

## Table of Contents

- [Toy Example: `_foobar` as a Dummy ATen Op](#toy-example-_foobar-as-a-dummy-aten-op)
- [Step 1 — Create `mlir_<op>_template.py`](#step-1--create-mlir_op_templatepy)
- [Step 2 — Add a Custom Lowering in `mlir_lowering.py`](#step-2--add-a-custom-lowering-in-mlir_loweringpy)
- [Step 3 — Register the Lowering via `lowerings.update(...)`](#step-3--register-the-lowering-via-loweringsupdate)
- [Step 4 — Add a Test (`test_<op>.py`)](#step-4--add-a-test-test_oppy)
- [Verifying the MLIR Output](#verifying-the-mlir-output)
- [Extending to Real-World (Complex) ATen Ops](#extending-to-real-world-complex-aten-ops)
- [Common Pitfalls and Edge Cases](#common-pitfalls-and-edge-cases)
- [Checklist: When a Custom Lowering Is Necessary](#checklist-when-a-custom-lowering-is-necessary)
- [Summary](#summary)

---

## Introduction

PyTorchSim executes PyTorch programs by **lowering ATen operators into MLIR**, followed by backend-specific code generation and simulation.

When PyTorch introduces a new ATen operator—or when PyTorchSim does not yet support an existing one—you must explicitly define how that operator is lowered.

This tutorial explains how to add such support using a simple, self-contained example.

We intentionally use `torch._foobar()` as a toy operator because:

- its semantics are simple,
- it avoids shape and layout corner cases,
- yet it still requires all integration steps needed by real operators.

By the end of this guide, you will understand:

- when a custom lowering is required,
- how MLIR templates are structured in PyTorchSim,
- how ATen operators are registered and dispatched,
- how to validate your implementation using tests.

---

## Expected Background

This guide assumes basic familiarity with:

- PyTorch ATen operators
- PyTorchSim’s MLIR frontend
- Python-based code generation templates

No prior experience writing MLIR is required.

> **Note**  
> If you are implementing a performance-critical or semantically complex operator (e.g., reductions, convolutions, attention), read the later sections on pitfalls and real-world extensions carefully.
