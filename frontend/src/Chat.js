import React, { useState, useEffect } from 'react';

const Chat = ({ userId }) => {
    const [messages, setMessages] = useState([]);
    const [input, setInput] = useState('');
    const [loading, setLoading] = useState(false);

    useEffect(() => {
        setMessages([{ text: 'Welcome back! How can I help you today?', sender: 'bot' }]);
    }, []);

    const sendMessage = async () => {
        if (!input.trim()) return;

        const newMessages = [...messages, { text: input, sender: 'user' }];
        setMessages(newMessages);
        setInput('');
        setLoading(true);

        try {
            const response = await fetch('http://127.0.0.1:5000/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ uid: userId, message: input })
            });

            if (!response.ok) throw new Error('Network response was not ok.');

            const data = await response.json();
            setMessages([...newMessages, { text: data.reply, sender: 'bot' }]);
        } catch (error) {
            setMessages([...newMessages, { text: 'Sorry, something went wrong. Please try again.', sender: 'bot' }]);
        } finally {
            setLoading(false);
        }
    };

    return (
        <div id="chat-container">
            <div className="chat-window" id="chat-window">
                {messages.map((msg, index) => (
                    <div key={index} className={`message ${msg.sender === 'user' ? 'user-message' : 'bot-message'}`}>
                        {msg.text}
                    </div>
                ))}
            </div>
            <div className="input-container">
                <input
                    type="text"
                    id="user-input"
                    placeholder="Type your message..."
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyPress={(e) => e.key === 'Enter' && sendMessage()}
                    disabled={loading}
                />
                <button id="send-btn" onClick={sendMessage} disabled={loading}>
                    Send
                </button>
            </div>
        </div>
    );
};

export default Chat;
