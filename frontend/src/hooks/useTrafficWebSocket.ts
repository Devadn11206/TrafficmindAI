import { useEffect, useRef, useState } from 'react';

export interface TrafficWsEvent {
  channel: string;
  type: string;
  data: Record<string, unknown>;
  timestamp: string;
}

const WS_BASE_URL =
  (import.meta.env.VITE_API_BASE_URL?.replace(/\/$/, '') || 'http://localhost:8000/api/v1')
    .replace(/^http/, 'ws') + '/ws';

export function useTrafficWebSocket(
  channels: string[],
  onEvent?: (event: TrafficWsEvent) => void
) {
  const [connected, setConnected] = useState(false);
  const [lastEvent, setLastEvent] = useState<TrafficWsEvent | null>(null);
  const onEventRef = useRef(onEvent);
  onEventRef.current = onEvent;

  const channelKey = channels.slice().sort().join(',');

  useEffect(() => {
    if (!channelKey) return;
    let closed = false;
    let retryDelay = 1000;
    let ws: WebSocket | null = null;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const connect = () => {
      if (closed) return;
      ws = new WebSocket(WS_BASE_URL);

      ws.onopen = () => {
        setConnected(true);
        retryDelay = 1000;
        for (const ch of channels) {
          ws?.send(JSON.stringify({ action: 'subscribe', channel: ch }));
        }
      };

      ws.onmessage = (msg) => {
        try {
          const parsed = JSON.parse(msg.data) as TrafficWsEvent;
          if (parsed.channel && parsed.type) {
            setLastEvent(parsed);
            onEventRef.current?.(parsed);
          }
        } catch {
          // ignore malformed messages
        }
      };

      ws.onclose = () => {
        setConnected(false);
        if (!closed) {
          timer = setTimeout(connect, retryDelay);
          retryDelay = Math.min(retryDelay * 2, 15000);
        }
      };

      ws.onerror = () => {
        ws?.close();
      };
    };

    connect();

    return () => {
      closed = true;
      if (timer) clearTimeout(timer);
      if (ws) {
        if (ws.readyState === WebSocket.CONNECTING) {
          const pendingWs = ws;
          pendingWs.onopen = () => pendingWs.close();
        } else if (ws.readyState === WebSocket.OPEN) {
          ws.close();
        }
      }
    };
  }, [channelKey]);

  return { connected, lastEvent };
}
