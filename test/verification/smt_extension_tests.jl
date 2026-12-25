# SPDX-License-Identifier: MPL-2.0
# Verdicts of `@prove` through AxiomSMTExt. Needs SMTLib in the environment and a
# solver on PATH, so CI runs it from the SMT job rather than from runtests.jl.

using Test
using Axiom
using SMTLib

@testset "AxiomSMTExt verdicts" begin
    @test Base.get_extension(Axiom, :AxiomSMTExt) !== nothing
    @test Axiom.get_smt_solver() !== nothing

    @test (@prove forall(x) x * x >= 0).status == :proven
    @test (@prove forall(x) x > 0).status == :disproven
    @test (@prove exists(x) x > 0).status == :proven
    @test (@prove exists(x) x * x < 0).status == :disproven

    # A property the solver rejects has no verdict: never :proven or :disproven.
    undeclared(q) = Axiom.ParsedProperty(q, Any[], :(x * x < 0), Expr[])
    @test Axiom.smt_proof(undeclared(:exists)).status == :unknown
    @test Axiom.smt_proof(undeclared(:forall)).status == :unknown
    @test (@prove ∀x. x * x >= 0).status == :unknown
end
