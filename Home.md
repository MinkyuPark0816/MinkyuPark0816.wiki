# How to add a New ATen Operator in PyTorchSim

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
- [Introduction](#Introduction)
- [Toy Example: `_foobar` as a Dummy ATen Op](#toy-example-_foobar-as-a-dummy-aten-op)
- [Step 1 — Create `mlir_<op>_template.py`](#step-1--create-mlir_op_templatepy)
- [Step 2 — Add a Custom Lowering fuction in `mlir_lowering.py`](#step-2--add-a-custom-lowering-function-in-mlir_loweringpy)
- [Step 3 — Register the Lowering via `lowerings.update(...)`](#step-3--register-the-lowering-via-loweringsupdate)
- [Step 4 — Add a Test (`test_<op>.py`)](#step-4--add-a-test-test_oppy)
<!-- - [Verifying the MLIR Output](#verifying-the-mlir-output) -->
<!-- - [Extending to Real-World (Complex) ATen Ops](#extending-to-real-world-complex-aten-ops) -->
<!-- - [Common Pitfalls and Edge Cases](#common-pitfalls-and-edge-cases) -->
<!-- - [Checklist: When a Custom Lowering Is Necessary](#checklist-when-a-custom-lowering-is-necessary) -->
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
## Toy Example: `_foobar` as a Dummy ATen Op

`_foobar` is a deliberately trivial ATen operator exposed in PyTorch as `torch._foobar`
(and also accessible via `torch.ops.aten._foobar`).

### Signature

From the PyTorch C++ API, `_foobar` has the following signature:

* `at::_foobar(const Tensor& self, bool arg1=true, bool arg2=true, bool arg3=true)`

In other words, it takes:
- one input tensor (`self`)
- three optional boolean flags (`arg1`, `arg2`, `arg3`)

### Behavior

In our Python checks, `_foobar` behaves like a simple **copy/identity-style op**:
- the output has the same shape and dtype as the input
- the output values match the input values

This is exactly what we want for a tutorial: the semantics are simple, so any failure is likely due to
integration issues (lowering/template/registration), not complicated math.

### Why `_foobar` ?

`_foobar` is intentionally a toy operator, but it goes through the same pipeline as real operators.
So the steps in this wiki can be applied in the same way:

1. create an MLIR template (`mlir_<op>_template.py`)
2. implement a custom lowering (`mlir_lowering.py`)
3. register it (`lowerings.update(...)`)
4. add a test (`test_<op>.py`)

Once you understand the full flow with `_foobar`, you can replace it with other ATen op and expand
the lowering/template logic as needed.

---



## Step 1 — Create `mlir_<op>_template.py`

This step defines an MLIR template for the new ATen operator.  
For `_foobar`, the template implements a minimal **identity-style kernel** that copies input elements to output elements.

We walk through the file top-down, highlighting the role of each section.


### File skeleton and imports  

Defines the core dependencies used to build an MLIR template, including:
- the base `MLIRTemplate` / `MLIRTemplateKernel` classes
- shared utilities from `mlir_common`
- symbolic helpers (e.g., `sympy`) for shape expressions

```
from typing import List, Optional
import sympy

from PyTorchSimFrontend.mlir.mlir_template import MLIRTemplate, MLIRTemplateKernel
from torch._inductor.ir import IRNode, Buffer
from PyTorchSimFrontend.mlir import mlir_common
```

### MLIR string template

Defines the raw MLIR code as a string template.
This template contains symbolic placeholders such as:

* problem size (`{{ M }}`)

* tile size (`{{ TILE }}`)

* input/output memref shapes

These placeholders will be filled later via `kernel.render_options`.

```
TEMPLATE = r"""
{{kernel.def_global_vars()}}

func.func @{{ KERNEL_NAME }} {{kernel.def_kernel(inputs=[X], outputs=[Y], names_str="X, Y", input_reorder=input_reorder)}} {
  %M_const = arith.constant {{ M }} : index
  %TILE_const = arith.constant {{ TILE }} : index
  affine.for %index0 = 0 to {{ M }} step {{ TILE }} {
    affine.for %t = 0 to {{ TILE }} step 1 {
      %g = arith.addi %index0, %t : index
      %cond = arith.cmpi slt, %g, %M_const : index
      scf.if %cond {
        %val = memref.load %X[%g] : {{ X_flat_mlir_shape }}
        memref.store %val, %Y[%g] : {{ Y_flat_mlir_shape }}
      }
    }
  } { outer_loop=true }
  return
}
"""
```



### Template class definition & `__init__`

Defines the `MLIRFoobarTemplate` class, which inherits from `MLIRTemplate`.
Initializes the template by calling the base class constructor to register:
* kernel name

* input nodes

* tensor layout

* optional input reordering behavior
```
class MLIRFoobarTemplate(MLIRTemplate):
    def __init__(self, input_nodes: List[IRNode], layout, input_reorder=None):
        # Initialize the MLIR template with the kernel name and input/output nodes.
        super().__init__("kernel", input_nodes, layout, input_reorder)
```

### Render entry point (`render`)

Defines the main render entry point for the template.
This method sets up the render signature and accepts optional hooks such as
template buffer nodes or epilogue nodes.

```
    def render(self,
               kernel: MLIRTemplateKernel,
               template_buffer_node = None,
               epilogue_nodes: Optional[List[IRNode]] = None,
               prologue_nodes: Optional[List[IRNode]] = None,
               tile_info = None,
               **kwargs):
```

### Output selection and basic setup

Selects the output buffer, binds symbolic names for input (`X`) and output (`Y`),
computes the problem size (`M`), and derives the tile size (`TILE`) from the kernel
configuration.

```
        if template_buffer_node is not None:
            self.output_node = template_buffer_node  
        if epilogue_nodes is not None and len(epilogue_nodes) > 0:
            self.output_node = epilogue_nodes[-1]  

        X = self.input_nodes[0]  
        Y = self.output_node 

        M = Y.get_numel()  
        TILE = kernel.vector_lane  
```

### Tile descriptors and indices

Builds multi-dimensional tile descriptors for the input and output tensors.
Both tiles share the same loop index to express elementwise access.


```
        vlane_stride = 1
        vlane_split_axis = 0
        X_tile_size = [TILE]
        X_tile_stride = [1]
        X_tile_desc = mlir_common.MLIRMultiDimTile(X_tile_size, kernel.vector_lane, vlane_split_axis, vlane_stride)
        X_tile_desc.set_tile_size_stride(X_tile_size, X_tile_stride)
        X_tile_desc.set_name("X_buffer")
        X_idx = [sympy.Symbol("index0")]

      
        Y_tile_size = [TILE]
        Y_tile_stride = [1]
        Y_tile_desc = mlir_common.MLIRMultiDimTile(Y_tile_size, kernel.vector_lane, vlane_split_axis, vlane_stride)
        Y_tile_desc.set_tile_size_stride(Y_tile_size, Y_tile_stride)
        Y_tile_desc.set_name("Y_buffer")
        Y_idx = [sympy.Symbol("index0")]
```

### Memref shape strings

Defines the memref type strings used in the MLIR template for both input and output.

```
        X_flat_mlir_shape = f"memref<{M}x{{DATA_STYPE}}>".replace('{DATA_STYPE}', 'f32')
        Y_flat_mlir_shape = f"memref<{M}x{{DATA_STYPE}}>".replace('{DATA_STYPE}', 'f32')
```

### Render options

Collects all symbolic values and configuration parameters into
`kernel.render_options`. These options are later used to render the MLIR string
template.

```
        kernel.render_options = dict(
            KERNEL_NAME=self.name,  
            kernel=kernel,  
            M=M,  
            TILE=TILE,  
            X=X, 
            Y=Y,  
            X_idx=X_idx,  
            Y_idx=Y_idx,  
            X_tile_desc=X_tile_desc, 
            Y_tile_desc=Y_tile_desc,  
            X_flat_mlir_shape=X_flat_mlir_shape,  
            Y_flat_mlir_shape=Y_flat_mlir_shape,  
            DATA_STYPE="f32", 
            input_reorder=self.input_reorder,  
        )
```

### Epilogue and exception metadata

Records metadata related to output buffers and element counts, which is useful for
exception handling and debugging.

```
        kernel.epilogue_info = dict(
            output_node=self.output_node.name, 
            sram_var="Y_buffer",  
            dram_var="Y",  
            dram_tile_desc=Y_tile_desc, 
        )

        kernel.exception_nodes["Y"] = {"numel": Y.get_numel()}
```

### Render MLIR and add loop metadata & Return

Renders the final MLIR code by substituting placeholders in the template and
attaches loop-related metadata. 
And returns the final MLIR string that will be consumed by the kernel.

```
        code = self._template_from_string(TEMPLATE).render(**kernel.render_options)
        kernel.add_loop_info([X.get_numel()], [kernel.vector_lane, kernel.vector_lane])

        return code
```

### Full `mlir_foobar_template.py`

Copy-paste the full reference implementation below to create `mlir_foobar_template.py`.

```
from typing import List, Optional
import sympy

from PyTorchSimFrontend.mlir.mlir_template import MLIRTemplate, MLIRTemplateKernel
from torch._inductor.ir import IRNode, Buffer
from PyTorchSimFrontend.mlir import mlir_common


TEMPLATE = r"""
{{kernel.def_global_vars()}}

func.func @{{ KERNEL_NAME }} {{kernel.def_kernel(inputs=[X], outputs=[Y], names_str="X, Y", input_reorder=input_reorder)}} {
  %M_const = arith.constant {{ M }} : index
  %TILE_const = arith.constant {{ TILE }} : index
  affine.for %index0 = 0 to {{ M }} step {{ TILE }} {
    affine.for %t = 0 to {{ TILE }} step 1 {
      %g = arith.addi %index0, %t : index
      %cond = arith.cmpi slt, %g, %M_const : index
      scf.if %cond {
        %val = memref.load %X[%g] : {{ X_flat_mlir_shape }}
        memref.store %val, %Y[%g] : {{ Y_flat_mlir_shape }}
      }
    }
  } { outer_loop=true }
  return
}
"""

class MLIRFoobarTemplate(MLIRTemplate):

    def __init__(self, input_nodes: List[IRNode], layout, input_reorder=None):
        # Initialize the MLIR template with the kernel name and input/output nodes.
        super().__init__("kernel", input_nodes, layout, input_reorder)

    def render(self,
               kernel: MLIRTemplateKernel,
               template_buffer_node = None,
               epilogue_nodes: Optional[List[IRNode]] = None,
               prologue_nodes: Optional[List[IRNode]] = None,
               tile_info = None,
               **kwargs):
        """Render the MLIR code for the `torch._foobar()` operation.

        This method generates the MLIR code by filling in the placeholders in the
        `TEMPLATE` string with the appropriate values for the input/output tensors,
        tile sizes, and other parameters.
        """
        if template_buffer_node is not None:
            self.output_node = template_buffer_node  
        if epilogue_nodes is not None and len(epilogue_nodes) > 0:
            self.output_node = epilogue_nodes[-1]  

        X = self.input_nodes[0] 
        Y = self.output_node  

        M = Y.get_numel() 
        TILE = kernel.vector_lane 

        vlane_stride = 1
        vlane_split_axis = 0
        X_tile_size = [TILE]
        X_tile_stride = [1]
        X_tile_desc = mlir_common.MLIRMultiDimTile(X_tile_size, kernel.vector_lane, vlane_split_axis, vlane_stride)
        X_tile_desc.set_tile_size_stride(X_tile_size, X_tile_stride)
        X_tile_desc.set_name("X_buffer")
        X_idx = [sympy.Symbol("index0")]

        Y_tile_size = [TILE]
        Y_tile_stride = [1]
        Y_tile_desc = mlir_common.MLIRMultiDimTile(Y_tile_size, kernel.vector_lane, vlane_split_axis, vlane_stride)
        Y_tile_desc.set_tile_size_stride(Y_tile_size, Y_tile_stride)
        Y_tile_desc.set_name("Y_buffer")
        Y_idx = [sympy.Symbol("index0")]

        X_flat_mlir_shape = f"memref<{M}x{{DATA_STYPE}}>".replace('{DATA_STYPE}', 'f32')
        Y_flat_mlir_shape = f"memref<{M}x{{DATA_STYPE}}>".replace('{DATA_STYPE}', 'f32')

        kernel.render_options = dict(
            KERNEL_NAME=self.name,  
            kernel=kernel,  
            M=M,  
            TILE=TILE,  
            X=X, 
            Y=Y,  
            X_idx=X_idx,  
            Y_idx=Y_idx,  
            X_tile_desc=X_tile_desc, 
            Y_tile_desc=Y_tile_desc,  
            X_flat_mlir_shape=X_flat_mlir_shape,  
            Y_flat_mlir_shape=Y_flat_mlir_shape,  
            DATA_STYPE="f32", 
            input_reorder=self.input_reorder,  
        )

        kernel.epilogue_info = dict(
            output_node=self.output_node.name, 
            sram_var="Y_buffer",  
            dram_var="Y",  
            dram_tile_desc=Y_tile_desc, 
        )

        kernel.exception_nodes["Y"] = {"numel": Y.get_numel()}

        code = self._template_from_string(TEMPLATE).render(**kernel.render_options)

        kernel.add_loop_info([X.get_numel()], [kernel.vector_lane, kernel.vector_lane])

        return code 
```


---

## Step 2 — Add a Custom Lowering Function in `mlir_lowering.py`

This function connects the ATen operator (`aten._foobar`) to the MLIR template by defining a custom lowering function.
Inductor invokes it during the lowering stage to decide how `_foobar` should be implemented.
The lowering is intentionally minimal and preserves the MLIR/template path, making it suitable for tutorial and testing scenarios.

```
def custom_foobar(a, *args, **kwargs):
  
    if isinstance(a, TensorBox):
        a.realize()
        layout = a.layout
        mlir_template = MLIRFoobarTemplate([a], layout)
        return mlir_template.generate().output_node()
 
    return a
```
* `a` (first argument): the actual input tensor, typically wrapped in a TensorBox during lowering.

* `isinstance(a, TensorBox)`: ensures we are in the expected Inductor IR path. If the input is already realized or of a different type, we skip template creation.

* `a.realize()`: materializes the input so the template sees a concrete buffer/IR node (required for correct layout and shape metadata).

* `layout = a.layout`: captures the Inductor layout (device, dtype, size, stride), which the MLIR template uses to construct memref types and tiling logic.

* `MLIRFoobarTemplate([a], layout)`: instantiates the MLIR template with the input node and layout.

* `generate().output_node()`: builds the template-backed Inductor IR node and returns it as the lowering result.

* fallback (`return a`): if the input is not a `TensorBox`, we return it unchanged to avoid type errors and preserve correctness.

This pattern is the standard “custom lowering function” shape you’ll reuse for other operators, with additional logic as the op becomes more complex.

---

## Expected Background

This guide assumes basic familiarity with:

- PyTorch ATen operators
- PyTorchSim’s MLIR frontend
- Python-based code generation templates

No prior experience writing MLIR is required.

> **Note**  
> If you are implementing a performance-critical or semantically complex operator (e.g. attention), read the later sections on pitfalls and real-world extensions carefully.
