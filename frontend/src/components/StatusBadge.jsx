import React from 'react';

export default function StatusBadge({ status }) {
  const getStatusConfig = () => {
    switch (status) {
      case 'online':
        return { text: 'Backend Ready', class: 'online' };
      case 'offline':
        return { text: 'Backend Unavailable', class: 'offline' };
      case 'checking':
      default:
        return { text: 'Checking API...', class: 'connecting' };
    }
  };

  const config = getStatusConfig();

  return (
    <div className="status-pill" title={`FastAPI Backend Status: ${config.text}`}>
      <span className={`status-dot ${config.class}`}></span>
      <span>{config.text}</span>
    </div>
  );
}
