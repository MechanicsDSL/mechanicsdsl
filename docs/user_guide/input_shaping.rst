Moving a Machine Without the Swing
==================================

A crane, a long robot arm or a camera on a boom keeps swinging after the motor
stops. Input shaping prevents that by changing the command, not the machine: each
move is sent as a few smaller copies of itself, timed so that the swing one copy
starts is cancelled by the next. It needs no sensor. The price is a fixed delay,
about one period of the swing.

``mechanics_dsl.control`` designs the shaper from a description of the machine.

From the command line
---------------------

.. code-block:: bash

   mechanicsdsl shape examples/dsl/gantry_crane.mdsl --drive x --dt 0.01 -o crane.h

``--drive`` names the coordinate that the motor controls. The command prints how the
machine swings, how long the shaper adds to each move and how far the frequency can
be out before it stops working, and writes a C header.

From Python
-----------

.. code-block:: python

   from pathlib import Path
   from mechanics_dsl import PhysicsCompiler
   from mechanics_dsl.control import SwayModel, trapezoidal_move

   compiler = PhysicsCompiler()
   compiler.compile_dsl(Path("gantry_crane.mdsl").read_text(), closed_form=False)

   model = SwayModel(compiler, driven="x")
   print(model.modes)                 # frequency, damping and share of the swing
   shaper = model.shaper("zvd")

   move = trapezoidal_move(3.0, max_speed=1.0, max_acceleration=0.8)
   before = model.simulate(move)
   after = model.simulate(shaper.shape_motion(move))

   Path("crane.h").write_text(shaper.to_c(dt=0.01, name="crane"))

``simulate`` uses the full nonlinear equations, so it shows what the linear design
leaves behind. For the crane above the load swings 113 mm either way after the plain
move, and less than 0.1 mm after the shaped one.

On the controller
-----------------

.. code-block:: c

   #include "crane.h"
   crane_t shaper;

   void setup(void) { crane_init(&shaper, start_position); }

   /* every 10 ms */
   void tick(void) { send_to_motor(crane_step(&shaper, wanted_position)); }

The header is C99 in single precision, with no heap and no maths library. It stores one
period of the command, so a slow swing sampled quickly needs memory: the crane above
takes 1.1 kB at 100 Hz, which is more than half of an Arduino Uno. Shape at a lower
rate if that is too much. Use one instance for each motor.

Choosing a shaper
-----------------

==========  =======================  ==================================
Kind        Added to each move       Frequency error for 5% of the swing
==========  =======================  ==================================
``zv``      half a period            3%
``zvd``     one period               14%
``zvdd``    one and a half periods   24%
==========  =======================  ==================================

``zvd`` is the default. ``shaper.frequency_band()`` gives the limits in hertz, and
``model.at({...})`` finds the frequency at another position without deriving the
equations again, which shows whether one shaper covers the whole range of movement.

What it cannot do
-----------------

- It cancels only the swing that the command causes. Wind, knocks and a load that is
  already swinging are left alone.
- The motor must follow the command. If it saturates or skips steps, the timing that
  shaping depends on is lost.
- The result is only as good as the frequency. Measure it on the machine if you can,
  and compare it with ``model.modes``.
- An upright load that would fall over by itself needs feedback; ``SwayModel`` refuses it.
- Systems with ``\constraint`` are not supported yet.

Reference
---------

N. C. Singer and W. P. Seering, "Preshaping Command Inputs to Reduce System Vibration",
*Journal of Dynamic Systems, Measurement, and Control* 112 (1990), 76-82.
