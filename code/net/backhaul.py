"""L0 net/backhaul.py: 원 서버 <-> RSU 단방향 지연과 바이트 집계(혼잡 모델 없음).

기본은 고정 지연 delay_s다. 12-16 Round 4(paper_design/20 4.1 결정 4): backhaul.dist가 exp 또는 sgamma이면
메시지마다 지연 = 고정 기저 base_s + 꼬리(지수 또는 감마)를 뽑는다. 평균은 delay_s에 맞춘다.
- exp:    base_s + Exp(평균 delay_s - base_s)
- sgamma: base_s + Gamma(모양 shape, 척도 (delay_s - base_s) / shape)  (shifted gamma)
RSU와 정책이 쓰는 값(분위수, lead, 만료 문턱, 제외 판정)은 그대로 delay_s(= 평균, 설정값)다.
"""
import numpy as np

DISTS = ("fixed", "exp", "sgamma")


class DelayDist:
    """메시지별 지연 난수. 단건(draw)은 묶음으로 미리 뽑아 쓴다. 구독 push 도착은 토픽별 고정 난수열로 만든다."""
    BLOCK = 65536

    def __init__(self, dist, mean_s, base_s, shape, seed):
        if dist not in ("exp", "sgamma"):
            raise ValueError(f"bad backhaul.dist {dist}")
        self.dist, self.mean, self.base, self.shape = dist, float(mean_s), float(base_s), float(shape)
        self.tail = self.mean - self.base
        if not (0.0 <= self.base < self.mean) or (dist == "sgamma" and self.shape <= 0):
            raise ValueError("backhaul: 0 <= base_s < delay_s, shape > 0")
        self.seed = int(seed)
        self._rng = np.random.default_rng([self.seed, 20261216, 1])
        self._buf, self._i = None, self.BLOCK

    def sample(self, rng, n):
        if self.dist == "exp":
            return self.base + rng.exponential(self.tail, n)
        return self.base + rng.gamma(self.shape, self.tail / self.shape, n)

    def draw(self):
        if self._i >= self.BLOCK:
            self._buf, self._i = self.sample(self._rng, self.BLOCK).tolist(), 0
        x = self._buf[self._i]
        self._i += 1
        return x

    def draw_n(self, n):
        return self.sample(self._rng, int(n))

    def push_arrivals(self, pubs, rid, tid, li):
        """구독 중 push 도착 시각. 발행 p마다 지연을 뽑고, 같은 연결로 순서대로 오므로(FIFO) 누적 최댓값을 쓴다.
        토픽별 난수열(seed, rid, tid, li)이라 사건 순서와 무관하다."""
        pubs = np.asarray(pubs, np.float64)
        rng = np.random.default_rng([self.seed, 20261216, 2, int(rid), int(tid), int(li)])
        if len(pubs) == 0:
            return pubs.copy()
        return np.maximum.accumulate(pubs + self.sample(rng, len(pubs)))


class Backhaul:
    def __init__(self, delay_s, cfg, book, seed=0):
        self.delay_s = float(delay_s)
        self.cfg = cfg
        self.book = book
        bh = getattr(cfg, "backhaul", {}) or {}
        self.dist = bh.get("dist", "fixed")
        self.sto = None
        if self.dist != "fixed":
            self.sto = DelayDist(self.dist, self.delay_s, bh.get("base_s", 0.005), bh.get("shape", 1.0), seed)

    def draw(self):
        """단방향 지연 1건(고정이면 delay_s)."""
        return self.delay_s if self.sto is None else self.sto.draw()

    def _count(self, t, msg, layer, count):
        nbytes = msg.size_bytes(self.cfg, layer) * count
        if msg.kind == "Data":
            self.book.on_backhaul(t, layer, nbytes, count)
        else:
            self.book.on_signal(t, msg.kind, nbytes, count, layer)

    def send(self, t, msg, layer=None, count=1, delay=None):
        """시각 t에 msg를 count건 보낸다. 도착 시각을 돌려준다.

        Data는 백홀 갱신 바이트(계층별), 나머지는 시그널링으로 센다.
        delay: 미리 뽑아 둔 이 메시지의 지연(투시 오라클이 시작 시각을 정할 때 뽑은 값, RsuBroker.force).
        """
        self._count(t, msg, layer, count)
        return t + (self.draw() if delay is None else delay)

    def send_batch(self, times, msg, layer):
        """여러 시각에 보낸 같은 메시지(push 묶음, 주기 갱신)를 한 번에 센다. 집계 창 안의 건만 더한다."""
        n = self.book.count_in_window(times)
        if n:
            self._count(self.book.t0, msg, layer, n)
        return n
