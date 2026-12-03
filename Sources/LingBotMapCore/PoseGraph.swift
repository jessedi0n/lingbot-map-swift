import Accelerate
import Foundation
import simd

/// A measured relative pose. For camera-to-world poses, the measurement is
/// `poses[from].inverse * poses[to]`, mapping points from camera `to` to camera `from`.
public struct PoseEdge: Sendable {
    public let from: Int
    public let to: Int
    public let relativeTransform: simd_float4x4
    /// Information weights on squared translation (meters) and rotation (radians) errors.
    public let translationWeight: Float
    public let rotationWeight: Float
    public let isLoopClosure: Bool

    public init(
        from: Int, to: Int, relativeTransform: simd_float4x4,
        translationWeight: Float = 1, rotationWeight: Float = 1, isLoopClosure: Bool = false
    ) {
        self.from = from
        self.to = to
        self.relativeTransform = relativeTransform
        self.translationWeight = translationWeight
        self.rotationWeight = rotationWeight
        self.isLoopClosure = isLoopClosure
    }
}

public struct PoseGraphResult: Sendable {
    public let optimizedTransforms: [simd_float4x4]
    /// Sum of weighted squared SE(3) log errors over odometry and loop edges.
    public let initialResidual: Float
    public let finalResidual: Float
    /// Number of accepted optimization steps.
    public let iterations: Int
    public let maxTranslationCorrection: Float
    public let maxRotationCorrectionDegrees: Float
}

public enum PoseGraphOptimizer {
    /// Anchors pose zero and fills missing sequential odometry with the relative
    /// transforms of the input poses. Explicit odometry can override those measurements.
    public static func optimize(
        poses: [simd_float4x4], edges: [PoseEdge], maxIterations: Int = 25
    ) -> PoseGraphResult {
        let original = poses.map(RigidPose.init)
        var constraints: [Constraint] = []
        var measuredSteps: Set<Int> = []
        for edge in edges {
            guard poses.indices.contains(edge.from), poses.indices.contains(edge.to), edge.from != edge.to,
                  edge.translationWeight.isFinite, edge.translationWeight >= 0,
                  edge.rotationWeight.isFinite, edge.rotationWeight >= 0,
                  edge.translationWeight > 0 || edge.rotationWeight > 0 else { continue }
            let measurement = RigidPose(edge.relativeTransform)
            guard measurement.isFinite else { continue }
            constraints.append(Constraint(from: edge.from, to: edge.to, inverseMeasurement: measurement.inverse,
                                          rotationWeight: Double(edge.rotationWeight), translationWeight: Double(edge.translationWeight)))
            if !edge.isLoopClosure, abs(edge.from - edge.to) == 1 { measuredSteps.insert(max(edge.from, edge.to)) }
        }

        guard original.allSatisfy(\.isFinite) else {
            return PoseGraphResult(optimizedTransforms: poses, initialResidual: .infinity, finalResidual: .infinity,
                                   iterations: 0, maxTranslationCorrection: 0, maxRotationCorrectionDegrees: 0)
        }
        for to in original.indices.dropFirst() where !measuredSteps.contains(to) {
            constraints.append(Constraint(from: to - 1, to: to, inverseMeasurement: original[to].inverse * original[to - 1],
                                          rotationWeight: 1, translationWeight: 1))
        }

        var current = original
        var energy = residual(current, constraints)
        let initialEnergy = energy
        var damping = 1e-5
        var iterations = 0
        for _ in 0..<max(0, maxIterations) {
            guard energy > 1e-22, !Task.isCancelled else { break }
            let step = solve(current, constraints, damping: damping)
            guard let step else { break }
            if step.allSatisfy({ abs($0) < 1e-9 }) { break }
            var trial = current
            for index in trial.indices.dropFirst() {
                let offset = 6 * (index - 1)
                let rotation = SIMD3(step[offset], step[offset + 1], step[offset + 2])
                let translation = SIMD3(step[offset + 3], step[offset + 4], step[offset + 5])
                trial[index] = trial[index] * .exp(rotation: rotation, translation: translation)
            }
            let nextEnergy = residual(trial, constraints)
            if nextEnergy < energy {
                current = trial
                iterations += 1
                let converged = energy - nextEnergy <= max(1e-22, energy * 1e-10)
                energy = nextEnergy
                damping = max(1e-10, damping / 3)
                if converged { break }
            } else {
                damping *= 10
            }
        }

        var maxTranslation: Double = 0
        var maxRotation: Double = 0
        for (old, new) in zip(original, current) {
            maxTranslation = max(maxTranslation, simd_distance(old.translation, new.translation))
            maxRotation = max(maxRotation, simd_length((old.inverse * new).rotationLog))
        }
        let transforms = Array(poses.prefix(1)) + current.dropFirst().map(\.matrix)
        return PoseGraphResult(optimizedTransforms: transforms, initialResidual: Float(initialEnergy), finalResidual: Float(energy),
                               iterations: iterations, maxTranslationCorrection: Float(maxTranslation),
                               maxRotationCorrectionDegrees: Float(maxRotation * 180 / .pi))
    }

    private struct Constraint {
        let from: Int
        let to: Int
        let inverseMeasurement: RigidPose
        let rotationWeight: Double
        let translationWeight: Double

        func error(_ relative: RigidPose) -> SIMD8<Double> {
            let (r, t) = (inverseMeasurement * relative).log
            let rotation = r * rotationWeight.squareRoot()
            let translation = t * translationWeight.squareRoot()
            return SIMD8(rotation.x, rotation.y, rotation.z, translation.x, translation.y, translation.z, 0, 0)
        }
    }

    private static func residual(_ poses: [RigidPose], _ constraints: [Constraint]) -> Double {
        constraints.reduce(0) { sum, edge in
            let error = edge.error(poses[edge.from].inverse * poses[edge.to])
            return sum + (error * error).sum()
        }
    }

    private static func solve(_ poses: [RigidPose], _ constraints: [Constraint], damping: Double) -> [Double]? {
        let size = 6 * (poses.count - 1)
        var rhs = [Double](repeating: 0, count: size)
        var diagonal = rhs
        var rows: [Int32] = [], columns: [Int32] = [], values: [Double] = []
        let epsilon = 1e-6
        let perturbations = (0..<6).map { component -> RigidPose in
            var rotation = SIMD3<Double>.zero, translation = SIMD3<Double>.zero
            if component < 3 { rotation[component] = epsilon } else { translation[component - 3] = epsilon }
            return .exp(rotation: rotation, translation: translation)
        }

        // Assemble only the blocks touched by each edge. Accelerate sums duplicate
        // coordinates before Cholesky factorization, so storage scales with edge count.
        for edge in constraints {
            let relative = poses[edge.from].inverse * poses[edge.to]
            let error = edge.error(relative)
            var jacobian: [(index: Int, value: SIMD8<Double>)] = []
            for (endpoint, isFrom) in [(edge.from, true), (edge.to, false)] where endpoint != 0 {
                for (component, perturbation) in perturbations.enumerated() {
                    let plus = isFrom ? perturbation.inverse * relative : relative * perturbation
                    let minus = isFrom ? perturbation * relative : relative * perturbation.inverse
                    jacobian.append((6 * (endpoint - 1) + component, (edge.error(plus) - edge.error(minus)) / (2 * epsilon)))
                }
            }

            for (entry, lhs) in jacobian.enumerated() {
                rhs[lhs.index] -= (lhs.value * error).sum()
                diagonal[lhs.index] += (lhs.value * lhs.value).sum()
                for other in 0...entry {
                    let rhs = jacobian[other]
                    rows.append(Int32(max(lhs.index, rhs.index)))
                    columns.append(Int32(min(lhs.index, rhs.index)))
                    values.append((lhs.value * rhs.value).sum())
                }
            }
        }

        for index in diagonal.indices {
            rows.append(Int32(index))
            columns.append(Int32(index))
            values.append(damping * max(diagonal[index], 1))
        }

        var attributes = SparseAttributes_t()
        attributes.kind = SparseSymmetric
        attributes.triangle = SparseLowerTriangle
        let matrix = SparseConvertFromCoordinate(Int32(size), Int32(size), values.count, 1, attributes, rows, columns, values)
        defer { SparseCleanup(matrix) }
        let factor = SparseFactor(SparseFactorizationCholesky, matrix)
        defer { SparseCleanup(factor) }
        guard factor.status == SparseStatusOK else { return nil }
        rhs.withUnsafeMutableBufferPointer { vector in
            SparseSolve(factor, DenseVector_Double(count: Int32(size), data: vector.baseAddress!))
        }
        return rhs.allSatisfy(\.isFinite) ? rhs : nil
    }
}

/// Unit-quaternion rigid motion with SE(3) exponential and principal logarithm.
struct RigidPose {
    let rotation: simd_quatd
    let translation: SIMD3<Double>

    init(_ matrix: simd_float4x4) {
        let basis = simd_double3x3(
            SIMD3<Double>(matrix.columns.0.xyz),
            SIMD3<Double>(matrix.columns.1.xyz),
            SIMD3<Double>(matrix.columns.2.xyz)
        )
        self.init(rotation: simd_quatd(basis), translation: SIMD3<Double>(matrix.columns.3.xyz))
    }

    private init(rotation: simd_quatd, translation: SIMD3<Double>) {
        self.rotation = rotation.normalized
        self.translation = translation
    }

    var isFinite: Bool {
        (0..<4).allSatisfy { rotation.vector[$0].isFinite } && (0..<3).allSatisfy { translation[$0].isFinite }
    }

    var matrix: simd_float4x4 {
        var matrix = simd_float4x4(simd_quatf(vector: SIMD4<Float>(rotation.vector)).normalized)
        matrix.columns.3 = SIMD4(SIMD3<Float>(translation), 1)
        return matrix
    }

    var inverse: Self {
        let inverted = rotation.conjugate
        return Self(rotation: inverted, translation: inverted.act(-translation))
    }

    static func * (left: Self, right: Self) -> Self {
        Self(rotation: left.rotation * right.rotation, translation: left.act(right.translation))
    }

    func act(_ point: SIMD3<Double>) -> SIMD3<Double> {
        rotation.act(point) + translation
    }

    static func exp(rotation w: SIMD3<Double>, translation v: SIMD3<Double>) -> Self {
        let angle = simd_length(w)
        let small = angle < 1e-4
        let angle2 = angle * angle
        let a = small ? 0.5 - angle2 / 24 : (1 - cos(angle)) / angle2
        let b = small ? 1.0 / 6 - angle2 / 120 : (angle - sin(angle)) / (angle2 * angle)
        let imaginaryScale = small ? 0.5 - angle2 / 48 : sin(angle / 2) / angle
        let wxv = simd_cross(w, v)
        return Self(rotation: simd_quatd(real: cos(angle / 2), imag: w * imaginaryScale),
                    translation: v + a * wxv + b * simd_cross(w, wxv))
    }

    var rotationLog: SIMD3<Double> {
        let imaginary = rotation.real < 0 ? -rotation.imag : rotation.imag
        let length = simd_length(imaginary)
        return length < 1e-10 ? 2 * imaginary : (2 * atan2(length, abs(rotation.real)) / length) * imaginary
    }

    var log: (rotation: SIMD3<Double>, translation: SIMD3<Double>) {
        let w = rotationLog
        let angle = simd_length(w)
        let angle2 = angle * angle
        let c = angle < 1e-4 ? 1.0 / 12 + angle2 / 720 : (1 - (angle / 2) / tan(angle / 2)) / angle2
        let wxt = simd_cross(w, translation)
        return (w, translation - 0.5 * wxt + c * simd_cross(w, wxt))
    }
}

private extension SIMD4 where Scalar == Float {
    var xyz: SIMD3<Float> { SIMD3(x, y, z) }
}
