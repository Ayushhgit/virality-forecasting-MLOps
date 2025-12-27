"""
Latency testing for inference API.

Design Decisions:
- Comprehensive latency profiling
- P50, P95, P99 percentile tracking
- Load testing with configurable concurrency
- SLA validation
"""

import asyncio
import logging
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional

import numpy as np

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

logger = logging.getLogger(__name__)


@dataclass
class LatencyResult:
    """Result of a single request."""
    request_id: int
    latency_ms: float
    status_code: int
    success: bool
    error: Optional[str] = None


@dataclass
class LatencyReport:
    """Comprehensive latency report."""
    total_requests: int
    successful_requests: int
    failed_requests: int

    # Latency percentiles (ms)
    p50: float
    p75: float
    p90: float
    p95: float
    p99: float
    p999: float

    mean: float
    std: float
    min: float
    max: float

    # Throughput
    requests_per_second: float
    total_duration_seconds: float

    # SLA compliance
    sla_threshold_ms: float = 50.0
    sla_compliant_ratio: float = 0.0

    def __str__(self) -> str:
        return f"""
Latency Report
==============
Total Requests: {self.total_requests}
Successful: {self.successful_requests} ({100*self.successful_requests/self.total_requests:.1f}%)
Failed: {self.failed_requests}

Latency (ms):
  P50:  {self.p50:.2f}
  P75:  {self.p75:.2f}
  P90:  {self.p90:.2f}
  P95:  {self.p95:.2f}
  P99:  {self.p99:.2f}
  P999: {self.p999:.2f}
  Mean: {self.mean:.2f} ± {self.std:.2f}
  Min:  {self.min:.2f}
  Max:  {self.max:.2f}

Throughput: {self.requests_per_second:.1f} req/s
Duration: {self.total_duration_seconds:.1f}s

SLA ({self.sla_threshold_ms}ms): {100*self.sla_compliant_ratio:.1f}% compliant
"""


class LatencyTester:
    """
    Load tester for inference API latency measurement.

    Supports:
    - Concurrent request testing
    - Warm-up phase
    - Configurable request patterns
    - Detailed latency analysis
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        timeout: float = 30.0,
    ):
        if not HAS_HTTPX:
            raise ImportError("httpx required for latency testing")

        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "LatencyTester":
        self._client = httpx.AsyncClient(timeout=self.timeout)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._client:
            await self._client.aclose()

    def _create_sample_request(self, request_id: int) -> dict:
        """Create a sample prediction request."""
        return {
            "content_id": f"test_content_{request_id}",
            "platform": "twitter",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "content": {
                "text": f"Test content for latency testing #{request_id}. "
                        f"This is a sample post to measure API latency.",
                "has_media": request_id % 3 == 0,
                "hashtags": ["test", "latency"],
            },
            "author": {
                "author_id": f"user_{request_id % 100}",
                "follower_count": np.random.randint(100, 100000),
                "verified": request_id % 10 == 0,
            },
            "prediction_window_hours": 24,
            "include_uncertainty": True,
        }

    async def _make_request(self, request_id: int) -> LatencyResult:
        """Make a single prediction request and measure latency."""
        if self._client is None:
            raise RuntimeError("Client not initialized")

        payload = self._create_sample_request(request_id)

        start_time = time.perf_counter()

        try:
            response = await self._client.post(
                f"{self.base_url}/predict",
                json=payload,
            )

            latency_ms = (time.perf_counter() - start_time) * 1000

            return LatencyResult(
                request_id=request_id,
                latency_ms=latency_ms,
                status_code=response.status_code,
                success=response.status_code == 200,
            )

        except Exception as e:
            latency_ms = (time.perf_counter() - start_time) * 1000
            return LatencyResult(
                request_id=request_id,
                latency_ms=latency_ms,
                status_code=0,
                success=False,
                error=str(e),
            )

    async def run_load_test(
        self,
        num_requests: int = 1000,
        concurrency: int = 10,
        warmup_requests: int = 50,
        sla_threshold_ms: float = 50.0,
    ) -> LatencyReport:
        """
        Run load test with specified parameters.

        Args:
            num_requests: Total number of requests to make
            concurrency: Number of concurrent requests
            warmup_requests: Warm-up requests (not counted in metrics)
            sla_threshold_ms: SLA threshold in milliseconds

        Returns:
            LatencyReport with comprehensive metrics
        """
        logger.info(
            f"Starting load test: {num_requests} requests, "
            f"{concurrency} concurrent, {warmup_requests} warmup"
        )

        # Warm-up phase
        if warmup_requests > 0:
            logger.info(f"Running {warmup_requests} warm-up requests...")
            warmup_tasks = [
                self._make_request(i)
                for i in range(warmup_requests)
            ]
            await asyncio.gather(*warmup_tasks)
            logger.info("Warm-up complete")

        # Main test
        results: List[LatencyResult] = []
        start_time = time.perf_counter()

        # Process in batches for controlled concurrency
        semaphore = asyncio.Semaphore(concurrency)

        async def bounded_request(request_id: int) -> LatencyResult:
            async with semaphore:
                return await self._make_request(request_id)

        tasks = [
            bounded_request(i)
            for i in range(num_requests)
        ]

        results = await asyncio.gather(*tasks)

        total_duration = time.perf_counter() - start_time

        # Compute report
        return self._compute_report(results, total_duration, sla_threshold_ms)

    def _compute_report(
        self,
        results: List[LatencyResult],
        total_duration: float,
        sla_threshold_ms: float,
    ) -> LatencyReport:
        """Compute comprehensive latency report."""
        successful = [r for r in results if r.success]
        failed = [r for r in results if not r.success]

        if not successful:
            logger.error("All requests failed!")
            return LatencyReport(
                total_requests=len(results),
                successful_requests=0,
                failed_requests=len(results),
                p50=0, p75=0, p90=0, p95=0, p99=0, p999=0,
                mean=0, std=0, min=0, max=0,
                requests_per_second=0,
                total_duration_seconds=total_duration,
                sla_threshold_ms=sla_threshold_ms,
            )

        latencies = [r.latency_ms for r in successful]

        # Compute percentiles
        p50 = np.percentile(latencies, 50)
        p75 = np.percentile(latencies, 75)
        p90 = np.percentile(latencies, 90)
        p95 = np.percentile(latencies, 95)
        p99 = np.percentile(latencies, 99)
        p999 = np.percentile(latencies, 99.9)

        # SLA compliance
        compliant = sum(1 for l in latencies if l <= sla_threshold_ms)
        sla_ratio = compliant / len(latencies)

        return LatencyReport(
            total_requests=len(results),
            successful_requests=len(successful),
            failed_requests=len(failed),
            p50=p50,
            p75=p75,
            p90=p90,
            p95=p95,
            p99=p99,
            p999=p999,
            mean=statistics.mean(latencies),
            std=statistics.stdev(latencies) if len(latencies) > 1 else 0,
            min=min(latencies),
            max=max(latencies),
            requests_per_second=len(results) / total_duration,
            total_duration_seconds=total_duration,
            sla_threshold_ms=sla_threshold_ms,
            sla_compliant_ratio=sla_ratio,
        )

    async def test_single_latency(self) -> LatencyResult:
        """Test single request latency."""
        return await self._make_request(0)

    async def test_batch_latency(
        self,
        batch_size: int = 10,
    ) -> LatencyResult:
        """Test batch endpoint latency."""
        if self._client is None:
            raise RuntimeError("Client not initialized")

        requests = [
            self._create_sample_request(i)
            for i in range(batch_size)
        ]

        payload = {"requests": requests, "parallel": True}

        start_time = time.perf_counter()

        try:
            response = await self._client.post(
                f"{self.base_url}/predict/batch",
                json=payload,
            )

            latency_ms = (time.perf_counter() - start_time) * 1000

            return LatencyResult(
                request_id=0,
                latency_ms=latency_ms,
                status_code=response.status_code,
                success=response.status_code == 200,
            )

        except Exception as e:
            latency_ms = (time.perf_counter() - start_time) * 1000
            return LatencyResult(
                request_id=0,
                latency_ms=latency_ms,
                status_code=0,
                success=False,
                error=str(e),
            )


async def run_latency_tests(
    base_url: str = "http://localhost:8000",
    num_requests: int = 1000,
    concurrency: int = 10,
) -> LatencyReport:
    """Convenience function to run latency tests."""
    async with LatencyTester(base_url) as tester:
        return await tester.run_load_test(
            num_requests=num_requests,
            concurrency=concurrency,
        )


def main():
    """CLI entry point for latency testing."""
    import argparse

    parser = argparse.ArgumentParser(description="Run latency tests on inference API")
    parser.add_argument("--url", default="http://localhost:8000", help="API base URL")
    parser.add_argument("--requests", type=int, default=1000, help="Number of requests")
    parser.add_argument("--concurrency", type=int, default=10, help="Concurrent requests")
    parser.add_argument("--warmup", type=int, default=50, help="Warm-up requests")
    parser.add_argument("--sla", type=float, default=50.0, help="SLA threshold (ms)")

    args = parser.parse_args()

    async def run():
        async with LatencyTester(args.url) as tester:
            report = await tester.run_load_test(
                num_requests=args.requests,
                concurrency=args.concurrency,
                warmup_requests=args.warmup,
                sla_threshold_ms=args.sla,
            )
            print(report)

    asyncio.run(run())


if __name__ == "__main__":
    main()
