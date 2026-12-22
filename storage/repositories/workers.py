"""Repository class for inference worker nodes."""

from __future__ import annotations

import datetime
from typing import List, Optional

from sqlalchemy.orm import Session

from storage.db_models import (
    WorkerNode,
)


class WorkerRepository:
    """Operations for Inference Worker Nodes registration and heartbeats."""

    def __init__(self, db: Session):
        self.db = db

    def register(
        self,
        worker_id: str,
        hostname: str,
        gpu_name: Optional[str] = None,
        gpu_memory_mb: int = 0,
        max_active_streams: int = 10,
        version: str = "1.0.0",
    ) -> WorkerNode:
        worker = self.db.query(WorkerNode).filter(WorkerNode.id == worker_id).first()
        if worker:
            worker.hostname = hostname
            worker.gpu_name = gpu_name
            worker.gpu_memory_mb = gpu_memory_mb
            worker.max_active_streams = max_active_streams
            worker.version = version
            worker.status = "ONLINE"
            worker.last_heartbeat = datetime.datetime.utcnow()
        else:
            worker = WorkerNode(
                id=worker_id,
                hostname=hostname,
                gpu_name=gpu_name,
                gpu_memory_mb=gpu_memory_mb,
                max_active_streams=max_active_streams,
                version=version,
                status="ONLINE",
                last_heartbeat=datetime.datetime.utcnow(),
            )
            self.db.add(worker)
        self.db.commit()
        self.db.refresh(worker)
        return worker

    def heartbeat(self, worker_id: str, active_camera_count: int = 0) -> Optional[WorkerNode]:
        worker = self.db.query(WorkerNode).filter(WorkerNode.id == worker_id).first()
        if worker:
            worker.last_heartbeat = datetime.datetime.utcnow()
            worker.active_camera_count = active_camera_count
            worker.status = "ONLINE"
            self.db.commit()
            self.db.refresh(worker)
        return worker

    def list_all(self) -> List[WorkerNode]:
        return self.db.query(WorkerNode).all()

    def get_by_id(self, worker_id: str) -> Optional[WorkerNode]:
        return self.db.query(WorkerNode).filter(WorkerNode.id == worker_id).first()
