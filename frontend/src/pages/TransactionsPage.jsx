// frontend/src/pages/TransactionsPage.jsx
import React, { useState, useEffect } from 'react';
import { useQueryClient, useQuery } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import { PlusCircle } from 'lucide-react';
import { useSearchParams } from 'react-router-dom';

import TransactionsList from '../components/Transactions';
import TransactionSummary from '../components/TransactionSummary';
import apiClient, {
  createTransaction,
  predictAndSaveForTransaction,
} from '../api/apiClient';

const TransactionsPage = () => {
  const [selectedTransactionId, setSelectedTransactionId] = useState(null);
  const [isAddModalOpen, setIsAddModalOpen] = useState(false);
  const [searchParams] = useSearchParams();
  const focusIdParam = searchParams.get('focus');
  const queryClient = useQueryClient();
  
  // Fetch transactions
  const { data: transactions = [] } = useQuery({
    queryKey: ['transactions'],
    queryFn: async () => {
      const res = await apiClient.get('/transactions');
      return res.data || [];
    },
  });

  // Handle focus parameter when transactions are loaded
  useEffect(() => {
    if (!focusIdParam || !transactions || transactions.length === 0) return;
    
    const focusId = Number(focusIdParam);
    if (isNaN(focusId)) return;
    
    // Check if the focused transaction exists in the list
    const transactionExists = transactions.some(tx => tx.id === focusId);
    if (transactionExists && selectedTransactionId !== focusId) {
      setSelectedTransactionId(focusId);
      
      // Optional: Scroll to the transaction in the list
      const element = document.getElementById(`transaction-${focusId}`);
      if (element) {
        element.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    }
  }, [focusIdParam, transactions, selectedTransactionId]);

  // -----------------------------
  // Handle adding a new transaction
  // -----------------------------
  const handleAddTransaction = async (transactionData) => {
    try {
      // Normalize payload for backend
      const payload = {
        amount: parseFloat(transactionData.amount),
        category: transactionData.category,
        // description is optional (not collected in the form yet)
        description: transactionData.description || '',
        // If user didn't pick a time, use "now" in ISO format
        timestamp: transactionData.timestamp
          ? new Date(transactionData.timestamp).toISOString()
          : new Date().toISOString(),
      };

      // 1) Create transaction in DB
      const newTransaction = await createTransaction(payload);

      // 2) Immediately call ML pipeline for this transaction (predict + SHAP + NLP + save)
      try {
        await predictAndSaveForTransaction(newTransaction);
        // Invalidate explanations for this specific transaction
        await queryClient.invalidateQueries(['explanations', newTransaction.id]);
      } catch (mlError) {
        console.error('Error running ML pipeline for transaction:', mlError);
        // We don't block the UI if ML fails; user still sees the transaction.
      }

      // 3) Refresh transactions list
      await queryClient.invalidateQueries(['transactions']);

      // 4) Select the newly created transaction so summary panel updates
      setSelectedTransactionId(newTransaction.id);
      setIsAddModalOpen(false);

      return { success: true };
    } catch (error) {
      console.error('Error adding transaction:', error);
      return {
        success: false,
        error: error?.response?.data?.detail || 'Failed to add transaction',
      };
    }
  };

  // -----------------------------
  // Handle feedback submission
  // -----------------------------
  const handleFeedbackSubmit = async (feedbackData) => {
    try {
      await apiClient.post('/feedbacks', {
        transaction_id: feedbackData.transactionId,
        feedback_text: feedbackData.isLegitimate
          ? 'User marked as legitimate'
          : 'User marked as fraud',
        is_anomaly_correct: feedbackData.isLegitimate,
        timestamp: feedbackData.timestamp,
      });

      // Refresh transactions (and anomalies indirectly)
      queryClient.invalidateQueries(['transactions']);

      return { success: true };
    } catch (error) {
      console.error('Error submitting feedback:', error);
      return {
        success: false,
        error: error?.response?.data?.detail || 'Failed to submit feedback',
      };
    }
  };

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="flex items-center justify-between mb-8">
        <div>
          <h1 className="text-2xl font-bold text-white">Transactions</h1>
          <p className="text-gray-400">
            View and manage your financial transactions
          </p>
        </div>
        <button
          onClick={() => setIsAddModalOpen(true)}
          className="flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-white/5 border border-white/10 hover:bg-white/10 rounded-lg transition-all duration-200 hover:shadow-md hover:shadow-pink-500/10"
        >
          <PlusCircle className="w-4 h-4" />
          <span>Add Transaction</span>
        </button>
      </div>

      {/* Main Content */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 flex-1 min-h-0">
        {/* Transactions List - 2/3 width on large screens */}
        <div className="lg:col-span-2 bg-white/5 backdrop-blur-sm border border-white/10 rounded-2xl p-6 overflow-hidden flex flex-col">
          <TransactionsList
            onSelectTransaction={setSelectedTransactionId}
            selectedTransactionId={selectedTransactionId}
          />
        </div>

        {/* Transaction Summary - 1/3 width on large screens */}
        <div className="lg:col-span-1 bg-white/5 backdrop-blur-sm border border-white/10 rounded-2xl p-6 overflow-hidden">
          <TransactionSummary
            transactionId={selectedTransactionId}
            onFeedbackSubmit={handleFeedbackSubmit}
          />
        </div>
      </div>

      {/* Add Transaction Modal */}
      {isAddModalOpen && (
        <div className="fixed inset-0 bg-black/70 backdrop-blur-sm flex items-center justify-center z-50 p-4">
          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.95 }}
            transition={{ duration: 0.2 }}
            className="bg-gray-800 rounded-2xl p-6 w-full max-w-md relative"
            onClick={(e) => e.stopPropagation()}
          >
            <h2 className="text-xl font-semibold text-white mb-6">
              Add New Transaction
            </h2>

            <form
              onSubmit={async (e) => {
                e.preventDefault();
                const formData = new FormData(e.target);
                const transactionData = {
                  amount: formData.get('amount'),
                  category: formData.get('category'),
                  timestamp: formData.get('timestamp'),
                  // description could be added as a field later if you want
                };

                const result = await handleAddTransaction(transactionData);
                if (result.success) {
                  setIsAddModalOpen(false);
                }
              }}
            >
              <div className="space-y-4">
                <div>
                  <label
                    htmlFor="amount"
                    className="block text-sm font-medium text-gray-300 mb-1"
                  >
                    Amount (₹)
                  </label>
                  <input
                    type="number"
                    id="amount"
                    name="amount"
                    step="0.01"
                    min="0"
                    required
                    className="w-full px-4 py-2 bg-gray-700 border border-gray-600 rounded-lg text-white focus:ring-2 focus:ring-blue-500 focus:border-transparent"
                  />
                </div>

                <div>
                  <label
                    htmlFor="category"
                    className="block text-sm font-medium text-gray-300 mb-1"
                  >
                    Category
                  </label>
                  <select
                    id="category"
                    name="category"
                    required
                    className="w-full px-4 py-2 bg-gray-700 border border-gray-600 rounded-lg text-white focus:ring-2 focus:ring-blue-500 focus:border-transparent"
                  >
                    <option value="">Select a category</option>
                    {/* ✅ Categories aligned with backend whitelist & training */}
                    <option value="Groceries">Groceries</option>
                    <option value="Utilities">Utilities</option>
                    <option value="Rent">Rent</option>
                    <option value="Dining">Dining</option>
                    <option value="Travel">Travel</option>
                    <option value="Healthcare">Healthcare</option>
                    <option value="Education">Education</option>
                    <option value="Entertainment">Entertainment</option>
                    <option value="Shopping">Shopping</option>
                    <option value="Transport">Transport</option>
                  </select>
                </div>

                <div>
                  <label
                    htmlFor="timestamp"
                    className="block text-sm font-medium text-gray-300 mb-1"
                  >
                    Date &amp; Time (optional)
                  </label>
                  <input
                    type="datetime-local"
                    id="timestamp"
                    name="timestamp"
                    className="w-full px-4 py-2 bg-gray-700 border border-gray-600 rounded-lg text-white focus:ring-2 focus:ring-blue-500 focus:border-transparent"
                  />
                </div>

                <div className="flex justify-end gap-3 pt-4">
                  <button
                    type="button"
                    onClick={() => setIsAddModalOpen(false)}
                    className="px-4 py-2 text-gray-300 hover:text-white font-medium"
                  >
                    Cancel
                  </button>
                  <button
                    type="submit"
                    className="px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white font-medium rounded-lg transition-colors"
                  >
                    Add Transaction
                  </button>
                </div>
              </div>
            </form>
          </motion.div>
        </div>
      )}
    </div>
  );
};

export default TransactionsPage;