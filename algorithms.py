# 스트리밍 알고리즘 4종 직접 구현 (외부 라이브러리 없이 표준 라이브러리만 사용)
#  - BloomFilter       : 원소 포함 여부 근사 판정
#  - CountMinSketch    : 항목별 빈도 근사 추정
#  - HyperLogLog       : 고유 원소 수 근사 추정
#  - ReservoirSampler  : 스트림에서 균등 표본 k개 추출 (Algorithm R)
import hashlib
import math
import random
from array import array

MASK64 = (1 << 64) - 1


def hash128(item: str, seed: int = 0):
    """blake2b 로 128비트 해시를 만든 뒤 64비트 두 개(h1, h2)로 나눔.
    seed 를 key 로 넣어서 서로 독립적인 해시 함수 집합을 만들 수 있다."""
    d = hashlib.blake2b(item.encode(), digest_size=16, key=seed.to_bytes(8, "little")).digest()
    return int.from_bytes(d[:8], "little"), int.from_bytes(d[8:], "little")


def hash64(item: str, seed: int = 0) -> int:
    d = hashlib.blake2b(item.encode(), digest_size=8, key=seed.to_bytes(8, "little")).digest()
    return int.from_bytes(d, "little")


# ---------------------------------------------------------------------
# 1. Bloom Filter
# ---------------------------------------------------------------------
class BloomFilter:
    """m 비트 배열 + k 개 해시 함수.
    k 개 해시는 Kirsch-Mitzenmacher 이중 해싱 g_i(x) = h1(x) + i*h2(x) (mod m) 으로 만든다.
    → 해시 계산은 원소당 1번이면 되고, 이론적인 FPR 은 k 개 독립 해시와 같다."""

    def __init__(self, m_bits: int, k: int, seed: int = 0):
        self.m = int(m_bits)
        self.k = int(k)
        self.seed = seed
        self.bits = bytearray((self.m + 7) // 8)
        self.n_added = 0

    def _positions(self, item):
        h1, h2 = hash128(item, self.seed)
        h2 |= 1  # h2 가 0 이면 모든 위치가 같아지므로 홀수로 만든다
        return [(h1 + i * h2) % self.m for i in range(self.k)]

    def add(self, item):
        for p in self._positions(item):
            self.bits[p >> 3] |= 1 << (p & 7)
        self.n_added += 1

    def __contains__(self, item):
        return all(self.bits[p >> 3] & (1 << (p & 7)) for p in self._positions(item))

    def add_and_check(self, item):
        """스트림 중복 판정용: 이미 있었는지 반환하고, 동시에 추가한다."""
        seen = True
        for p in self._positions(item):
            byte, bit = p >> 3, 1 << (p & 7)
            if not self.bits[byte] & bit:
                seen = False
                self.bits[byte] |= bit
        self.n_added += 1
        return seen

    def size_bytes(self):
        return len(self.bits)

    @staticmethod
    def theoretical_fpr(m, k, n):
        return (1 - math.exp(-k * n / m)) ** k

    @staticmethod
    def optimal_k(m, n):
        return max(1, round(m / n * math.log(2)))


# ---------------------------------------------------------------------
# 2. Count-Min Sketch
# ---------------------------------------------------------------------
class CountMinSketch:
    """d 행 × w 열 카운터 표. 각 행마다 다른 해시로 열을 고르고 +1.
    추정값 = d 개 칸 중 최솟값 → 항상 실제 이상(과대추정만 발생).
    보장: 확률 1-δ 로 오차 ≤ εN  (ε = e/w, δ = e^-d)"""

    def __init__(self, width: int, depth: int, seed: int = 0):
        self.w = int(width)
        self.d = int(depth)
        self.seed = seed
        self.table = [array("I", [0]) * self.w for _ in range(self.d)]  # 32비트 카운터
        self.N = 0

    def _cols(self, item):
        h1, h2 = hash128(item, self.seed)
        h2 |= 1
        return [(h1 + i * h2) % self.w for i in range(self.d)]

    def add(self, item, count: int = 1):
        for row, c in zip(self.table, self._cols(item)):
            row[c] += count
        self.N += count

    def estimate(self, item):
        return min(row[c] for row, c in zip(self.table, self._cols(item)))

    def size_bytes(self):
        return self.w * self.d * 4

    @property
    def epsilon(self):
        return math.e / self.w

    @property
    def delta(self):
        return math.exp(-self.d)


# ---------------------------------------------------------------------
# 3. HyperLogLog
# ---------------------------------------------------------------------
class HyperLogLog:
    """해시의 앞 p 비트로 버킷(m = 2^p 개)을 고르고,
    나머지 비트에서 '처음 1이 나오는 위치(선행 0의 개수 + 1)'의 최댓값을 버킷에 저장.
    추정값 = α_m · m² / Σ 2^(-M[j])  (+ 작은 값 구간은 Linear Counting 으로 보정)"""

    def __init__(self, p: int, seed: int = 0):
        assert 4 <= p <= 18
        self.p = p
        self.m = 1 << p
        self.seed = seed
        self.registers = bytearray(self.m)
        if self.m == 16:
            self.alpha = 0.673
        elif self.m == 32:
            self.alpha = 0.697
        elif self.m == 64:
            self.alpha = 0.709
        else:
            self.alpha = 0.7213 / (1 + 1.079 / self.m)

    def add(self, item):
        self.add_hash(hash64(item, self.seed))

    def add_hash(self, x: int):
        """이미 계산된 64비트 해시값으로 갱신 (파라미터 실험에서 해시 재사용용)"""
        j = x >> (64 - self.p)                    # 앞 p 비트 → 버킷 번호
        w = (x << self.p) & MASK64                # 나머지 (64-p) 비트
        rho = (64 - self.p + 1) if w == 0 else (64 - w.bit_length() + 1)
        if rho > self.registers[j]:
            self.registers[j] = rho

    def count(self):
        Z = sum(2.0 ** -r for r in self.registers)
        E = self.alpha * self.m * self.m / Z
        V = self.registers.count(0)
        if E <= 2.5 * self.m and V > 0:          # 작은 범위 보정 (Linear Counting)
            E = self.m * math.log(self.m / V)
        return E

    def size_bytes(self):
        # 레지스터 1개는 6비트면 충분(최대 64)하지만 구현은 1바이트씩 사용
        return self.m

    @staticmethod
    def standard_error(p):
        return 1.04 / math.sqrt(1 << p)


# ---------------------------------------------------------------------
# 4. Reservoir Sampling (Algorithm R)
# ---------------------------------------------------------------------
class ReservoirSampler:
    """처음 k 개는 그대로 저장, i 번째(i > k) 원소는 확률 k/i 로 기존 표본 중 하나와 교체.
    → 스트림 길이를 몰라도 모든 원소가 표본에 들어갈 확률이 정확히 k/N 이 된다."""

    def __init__(self, k: int, seed: int = 0):
        self.k = int(k)
        self.sample = []
        self.n_seen = 0
        self.rng = random.Random(seed)

    def add(self, item):
        self.n_seen += 1
        if len(self.sample) < self.k:
            self.sample.append(item)
        else:
            j = self.rng.randrange(self.n_seen)  # 0 ~ n_seen-1
            if j < self.k:
                self.sample[j] = item
