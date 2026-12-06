using Test
using LinearAlgebra
using EulerianFSI
using EulerianFSI.LogStructureTensor

# Statements verified here are of two kinds. Exact-arithmetic identities of the
# method are checked with rational arithmetic or to a few rounding errors of
# the quantities involved; floating-point conditioning (the growth of cosh r
# and the rounding of r = |Psi|) enters only through explicitly scaled bounds.

@testset "Log structure tensor: kinematic functions without cancellation" begin
    LT = EulerianFSI.LogStructureTensor
    setprecision(BigFloat, 256) do
        g_ref(r) = r == 0 ? big(-1) / 3 : (1 - big(r) * coth(big(r))) / big(r)^2
        h_ref(r) = r == 0 ? big(1) : big(r) * coth(big(r))
        s_ref(r) = r == 0 ? big(1) : sinh(big(r)) / big(r)
        radii = vcat(0.0, 10.0 .^ range(-12, log10(30.0); length=600),
                     [1e-4, 1e-3, 2.0, prevfloat(3.0), 3.0, nextfloat(3.0)])
        for (f, ref) in ((LT._rcoth_defect, g_ref), (LT._rcoth, h_ref), (LT._sinhc, s_ref))
            worst = maximum(r -> Float64(abs(f(r) - ref(r)) / abs(ref(r))), radii)
            @test worst <= 4 * eps(Float64)
        end
    end
    # Removable limits H(0) = 1 and g(0) = -1/3.
    @test LT._rcoth(0.0) == 1.0
    @test LT._rcoth_defect(0.0) == -1.0 / 3.0
    @test LT._sinhc(0.0) == 1.0
end

@testset "Log structure tensor: elastic strain exp(Psi) - I" begin
    setprecision(BigFloat, 256) do
        for r in vcat(0.0, 10.0 .^ range(-12, log10(30.0); length=200)), theta in (0.3, 1.9, 3.7, 5.1)
            p, q = r * cos(theta), r * sin(theta)
            e = elastic_strain_from_psi(p, q)
            P, Q = big(p), big(q)
            R = sqrt(P^2 + Q^2)
            s = R == 0 ? big(1) : sinh(R) / R
            exact = ((cosh(R) - 1) + s * P, (cosh(R) - 1) - s * P, s * Q)
            # Componentwise error relative to the size cosh(r) - 1 + sinh(r) of
            # the entries; the factor 1 + r accounts for the rounding of r.
            scale = R == 0 ? big(1) : (cosh(R) - 1) + s * R
            @test all(Float64(abs(e[k] - exact[k]) / scale) <= 8 * (1 + r) * eps(Float64) for k in 1:3)
        end
    end
    # Consistency with the exponential away from the small-r regime.
    for (p, q) in ((0.3, -0.2), (1.7, 0.4), (-4.0, 2.5))
        sxx, syy, sxy = sigma_from_psi(p, q)
        exx, eyy, exy = elastic_strain_from_psi(p, q)
        @test exx ≈ sxx - 1.0 rtol=1e-13
        @test eyy ≈ syy - 1.0 rtol=1e-13
        @test exy ≈ sxy rtol=1e-13
    end
    # Relative accuracy as r -> 0, where sigma - I loses all digits.
    exx, eyy, exy = elastic_strain_from_psi(1e-10, -2e-10)
    @test exx ≈ 1e-10 rtol=1e-9
    @test eyy ≈ -1e-10 rtol=1e-9
    @test exy ≈ -2e-10 rtol=1e-9
    @test elastic_strain_from_psi(0.0, 0.0) == (0.0, 0.0, 0.0)
    p = [0.1 -0.4; 2.0 0.0]
    q = [0.0 0.3; -1.0 1e-9]
    exx, eyy, exy = similar(p), similar(p), similar(p)
    elastic_strain_from_psi!(exx, eyy, exy, p, q)
    @test all((exx[k], eyy[k], exy[k]) == elastic_strain_from_psi(p[k], q[k]) for k in eachindex(p))
end
