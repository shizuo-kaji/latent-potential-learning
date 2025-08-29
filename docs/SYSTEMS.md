# Synthetic Systems

The data generator provides several systems with different characteristics.

## damped_oscillator (2D)

- State `[q, p]` with `dq/dt = p`, `dp/dt = -ω₀² q - a p`.
- Linear, stable dynamics.

## double_well (2D gradient)

- Gradient flow with a double-well potential in the first coordinate and quadratic in the second.
- Multiple stable equilibria.

## lorenz (3D chaotic)

- Standard Lorenz-63 system, three-dimensional chaotic attractor.
- Non-gradient system used to test modeling capacity.

## quadratic_grad (nD gradient)

- Potential `V(x) = 0.5 ∑ λᵢ xᵢ²` (diagonal positive λ).
- Pure gradient flow, exactly of the modeled class.

## himmelblau_grad (2D gradient, multi-well)

- Potential `V(x,y) = (x² + y − 11)² + (x + y² − 7)²` with multiple local minima/maxima.
- Vector field is clipped in magnitude during synthetic generation to avoid numeric blow-ups for large states.

Notes
- All systems are sampled with non-uniform `dt` and variable trajectory lengths.
- The evaluation plots project to a 2D PCA plane if `n > 2`.

