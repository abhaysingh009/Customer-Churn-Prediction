import { useCallback, useEffect, useState } from "react";
import { fetchBackendHealth } from "@/services/healthService";
import type { BackendConnectionStatus } from "@/types/api";

const HEALTH_POLL_INTERVAL_MS = 30000;

export function useBackendHealth() {
  const [status, setStatus] = useState<BackendConnectionStatus>("Checking");
  const [serviceName, setServiceName] = useState<string | null>(null);

  const checkHealth = useCallback(async () => {
    try {
      const res = await fetchBackendHealth();
      if (res.status === "healthy") {
        setStatus("Connected");
        setServiceName(res.service);
      } else {
        setStatus("Disconnected");
        setServiceName(null);
      }
    } catch {
      setStatus("Disconnected");
      setServiceName(null);
    }
  }, []);

  useEffect(() => {
    void checkHealth();
    const timer = window.setInterval(() => {
      void checkHealth();
    }, HEALTH_POLL_INTERVAL_MS);

    return () => {
      window.clearInterval(timer);
    };
  }, [checkHealth]);

  return { status, serviceName, refresh: checkHealth };
}
