"""
Eksperyment Bella dla nierówności CHSH w Qiskit.

Struktura:
    CHSHExperiment (klasa abstrakcyjna)   - liczy korelatory i wartość S
      |- BellStateCHSH                    - stan splątany (|00> + |11>)/sqrt(2)
      |- ClassicalSourceCHSH              - BONUS: klasyczne źródło (mieszanina)

CHSH:  S = <AB> + <AB'> + <A'B> - <A'B'>
    teoria klasyczna (zmienne ukryte):  |S| <= 2
    mechanika kwantowa (Tsirelson):     |S| <= 2*sqrt(2) ~ 2.828
"""
from __future__ import annotations

import itertools
from abc import ABC, abstractmethod

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, SparsePauliOp, Statevector

# Kolejność kluczy ma znaczenie: ostatni korelator wchodzi do S ze znakiem minus.
CHSH_KEYS = ("AB", "AB_prime", "A_prime_B", "A_prime_B_prime")
CHSH_SIGNS = {"AB": +1, "AB_prime": +1, "A_prime_B": +1, "A_prime_B_prime": -1}


def standard_chsh_settings() -> dict[str, SparsePauliOp]:
    """
    Ustawienia pomiarowe jak w example.py.
    Etykiety Paulich są little-endian: "XZ" = X(q1) Z(q0).

        Alice (qubit 0):  A = Z,          A' = X
        Bob   (qubit 1):  B = (Z + X)/√2, B' = (Z - X)/√2
    """
    r = 1.0 / np.sqrt(2.0)
    return {
        "AB": SparsePauliOp.from_list([("ZZ", r), ("XZ", r)]),
        "AB_prime": SparsePauliOp.from_list([("ZZ", r), ("XZ", -r)]),
        "A_prime_B": SparsePauliOp.from_list([("ZX", r), ("XX", r)]),
        "A_prime_B_prime": SparsePauliOp.from_list([("ZX", r), ("XX", -r)]),
    }


# --------------------------------------------------------------------------
# Klasa nadrzędna
# --------------------------------------------------------------------------
class CHSHExperiment(ABC):
    """Liczy wszystko, co dotyczy CHSH. Dzieci dostarczają tylko stan i ustawienia."""

    CLASSICAL_BOUND = 2.0
    TSIRELSON_BOUND = 2.0 * np.sqrt(2.0)

    # --- to muszą dostarczyć klasy podrzędne --------------------------------
    @abstractmethod
    def prepare_state(self) -> Statevector | DensityMatrix:
        """Stan wysyłany do Alice i Boba."""

    @abstractmethod
    def measurement_settings(self) -> dict[str, SparsePauliOp]:
        """Słownik: nazwa pary ustawień -> obserwabla A⊗B."""

    # --- obliczenia (wspólne) ----------------------------------------------
    def __init__(self) -> None:
        self.state = self.prepare_state()
        self.settings = self.measurement_settings()
        missing = set(CHSH_KEYS) - set(self.settings)
        if missing:
            raise ValueError(f"Brakuje ustawień pomiarowych: {sorted(missing)}")

    def correlators(self) -> dict[str, float]:
        """Dokładne wartości oczekiwane (granica nieskończenie wielu pomiarów)."""
        return {
            name: float(np.real(self.state.expectation_value(op)))
            for name, op in self.settings.items()
        }

    def chsh_value(self, correlators: dict[str, float] | None = None) -> float:
        c = correlators if correlators is not None else self.correlators()
        return sum(CHSH_SIGNS[k] * c[k] for k in CHSH_KEYS)

    def is_violated(self, correlators: dict[str, float] | None = None) -> bool:
        return abs(self.chsh_value(correlators)) > self.CLASSICAL_BOUND + 1e-12

    # --- symulacja skończonej liczby pomiarów (szum statystyczny) -----------
    def estimate_correlators(self, shots: int = 10_000, seed: int | None = None):
        """
        Szacuje korelatory z `shots` pomiarów na każdy wyraz Pauliego.
        (Uproszczenie: każdy wyraz ZZ, XZ, ... mierzymy osobno.)
        """
        rng = np.random.default_rng(seed)
        result = {}
        for name, op in self.settings.items():
            labels = op.paulis.to_labels()
            coeffs = np.real(op.coeffs)
            result[name] = sum(
                c * self._sample_pauli(lab, shots, rng)
                for lab, c in zip(labels, coeffs)
            )
        return result

    def _sample_pauli(self, label: str, shots: int, rng) -> float:
        n = len(label)
        rotation = QuantumCircuit(n)
        for i, ch in enumerate(label):
            q = n - 1 - i  # little-endian
            if ch == "X":
                rotation.h(q)
            elif ch == "Y":
                rotation.sdg(q)
                rotation.h(q)
        probs = self.state.evolve(rotation).probabilities_dict()
        bitstrings = list(probs)
        p = np.array([probs[b] for b in bitstrings], dtype=float)
        counts = rng.multinomial(shots, p / p.sum())
        total = 0
        for bits, cnt in zip(bitstrings, counts):
            sign = 1
            for i, ch in enumerate(label):
                if ch != "I" and bits[i] == "1":
                    sign = -sign
            total += sign * cnt
        return total / shots

    # --- ciekawostka: dowód granicy 2 dla teorii klasycznych ---------------
    @staticmethod
    def classical_bound_bruteforce() -> float:
        """Sprawdza wszystkie 16 deterministycznych strategii (A,A',B,B' = ±1)."""
        best = 0
        for a, ap, b, bp in itertools.product((-1, 1), repeat=4):
            best = max(best, abs(a * b + a * bp + ap * b - ap * bp))
        return best

    def report(self, shots: int | None = None, seed: int | None = None) -> None:
        corr = self.correlators()
        print(f"=== {self.__class__.__name__} ===")
        for k in CHSH_KEYS:
            print(f"  <{k:<16}> = {corr[k]: .4f}")
        s = self.chsh_value(corr)
        print(f"  S (dokładnie)      = {s:.4f}")
        if shots:
            est = self.estimate_correlators(shots, seed)
            print(f"  S ({shots} pomiarów) = {self.chsh_value(est):.4f}")
        verdict = "NARUSZONA (kwantowo!)" if self.is_violated(corr) else "spełniona (klasycznie)"
        print(f"  limit klasyczny = {self.CLASSICAL_BOUND}, "
              f"Tsirelson = {self.TSIRELSON_BOUND:.4f} -> nierówność {verdict}\n")


# --------------------------------------------------------------------------
# Klasa podrzędna: stan Bella
# --------------------------------------------------------------------------
class BellStateCHSH(CHSHExperiment):
    """Eksperyment ze stanem splątanym (|00> + |11>)/sqrt(2)."""

    def prepare_state(self) -> Statevector:
        circuit = QuantumCircuit(2, name="Bell state")
        circuit.h(0)
        circuit.cx(0, 1)
        self.circuit = circuit
        # potrzebujemy stanu, nie obwodu:
        return Statevector.from_instruction(circuit)

    def measurement_settings(self) -> dict[str, SparsePauliOp]:
        return standard_chsh_settings()


# --------------------------------------------------------------------------
# BONUS: klasyczne źródło
# --------------------------------------------------------------------------
class ClassicalSourceCHSH(CHSHExperiment):
    """
    Źródło klasyczne: rzuca monetą i wysyła OBU stronom ten sam wynik:
        rho = 1/2 (|00><00| + |11><11|)
    Jest korelowane (w bazie Z zawsze zgodne), ale NIE splątane
    - to model ze wspólną zmienną ukrytą (wynikiem rzutu monetą).
    """

    def prepare_state(self) -> DensityMatrix:
        zero_zero = DensityMatrix(Statevector.from_label("00"))
        one_one = DensityMatrix(Statevector.from_label("11"))
        return 0.5 * zero_zero + 0.5 * one_one

    def measurement_settings(self) -> dict[str, SparsePauliOp]:
        return standard_chsh_settings()


if __name__ == "__main__":
    print(f"Brute force po strategiach klasycznych: max |S| = "
          f"{CHSHExperiment.classical_bound_bruteforce()}\n")
    BellStateCHSH().report(shots=20_000, seed=7)
    ClassicalSourceCHSH().report(shots=20_000, seed=7)
