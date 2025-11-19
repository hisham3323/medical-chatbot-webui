import React, { useState, useContext, useEffect } from 'react';
import { AuthContext } from '../context/AuthContext';
import './Chat.css';

const Chat = () => {
    const [messages, setMessages] = useState([]);
    const [userInput, setUserInput] = useState('');
    const [loading, setLoading] = useState(false);
    const { user } = useContext(AuthContext);

    useEffect(() => {
        if (user) {
            addMessage(`Welcome! How can I help you today?`, 'bot');
        }
    }, [user]);

    const addMessage = (message, sender) => {
        setMessages(prevMessages => [...prevMessages, { text: message, sender }]);
    };

    const sendMessage = async () => {
        const messageText = userInput.trim();
        if (!messageText || !user) return;

        addMessage(messageText, 'user');
        setUserInput('');
        setLoading(true);

        try {
            const response = await fetch('http://127.0.0.1:5000/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ uid: user.id, message: messageText })
            });
            if (!response.ok) throw new Error('Network response was not ok.');
            const data = await response.json();
            addMessage(data.reply, 'bot');
        } catch (error) {
            addMessage('Sorry, something went wrong. Please try again.', 'bot');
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
                    value={userInput}
                    onChange={(e) => setUserInput(e.target.value)}
                    onKeyPress={(event) => { if (event.key === 'Enter') sendMessage(); }}
                    disabled={loading}
                />
                <button id="send-btn" onClick={sendMessage} disabled={loading}>
                    {loading ? '...' : 'Send'}
                </button>
            </div>
        </div>
    );
};

export default Chat;
